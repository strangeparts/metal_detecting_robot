"""Closed-loop smoke run of the whole metal-found sequence on fake hardware.

This is a SCRIPT, not a unit test - it is deliberately not named
`*_test.py`, so pytest never collects it, and real `time.sleep` is fine
here: StateMachine paces itself with `enforce_duration`, so a tick really
takes 0.05-0.2 s of wall clock and the whole run takes tens of seconds.
The unit suite (`state_machine_test.py`, `vesc_test.py`) injects a clock
instead; this one exists to prove the pieces fit together in real time.

What it exercises, end to end, against the production StateMachine:

  * one FakeVESCController shared by FakeSensors and FakeGPS, so commanded
    wheel speeds are what moves the robot and turns its heading - the
    waggle converges on a heading the robot actually reached rather than
    running RotateToYaw out to its timeout
  * polygon -> path -> Start Search -> SCANNING
  * a detector hit and the full BACKUP / 4 waggle sets / 3 creeps sequence
    back to SCANNING
  * a manual jog running to completion and parking in STOPPED
  * a websocket reconnect (sync_client_callback) leaving the waypoint index
    alone and sending only JSON-serialisable payloads

Run it with the dev venv, from anywhere:

    python/dev/.venv/bin/python python/dev/smoke_sequence.py

Exits 0 on success, 1 on any failed check. Set LOG_LEVEL=INFO (or DEBUG)
to see the state machine's own logging alongside the checks.
"""
import json
import logging
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.abspath(os.path.join(HERE, ".."))

# Make the `arduino` stub package (here in dev/) and the real state_machine
# importable. These have to stay at module scope - the imports below depend
# on them.
sys.path.insert(0, HERE)
sys.path.insert(0, PYTHON_DIR)

from fakes import (  # noqa: E402
  FakeAudioMonitor,
  FakeGPS,
  FakeSensors,
  FakeVacuum,
  FakeVESCController,
)
import logging_setup  # noqa: E402
from state_machine import State, StateMachine  # noqa: E402


# A ~22 m x 21 m square on the Dinosaur Park-n-Ride lot in Golden; the same one the unit tests use.
# Small enough to stay well under MAX_ESTIMATED_WAYPOINTS.
POLYGON = [[39.701, -105.2042], [39.7012, -105.2042], [39.7012, -105.20395], [39.701, -105.20395]]

# Wall-clock ceilings. The search sequence is the long one: a 1 m backup
# plus twelve waggles and three creeps, all at 0.05 s ticks.
SETUP_CEILING_S = 20.0
SEQUENCE_CEILING_S = 90.0
JOG_CEILING_S = 30.0
SCAN_CEILING_S = 20.0


class ToggleableDetector(FakeAudioMonitor):
  """FakeAudioMonitor whose is_above() this script drives by hand."""

  def __init__(self):
    super().__init__()
    self.above = False

  def is_above(self):
    return self.above


def main():
  # Default the console to WARNING so the checks below stand out; LOG_LEVEL
  # still wins when it is set, which is how you debug a failed run.
  logging_setup.configure_console_logging(
    level=None if os.environ.get("LOG_LEVEL") else logging.WARNING)

  # StateMachine reads and writes saved_parameters.json in the cwd. Run in a
  # throwaway directory so a smoke run never restores from, or clobbers, the
  # file the dev harness and the bot actually use.
  workdir = tempfile.mkdtemp(prefix="mdb-smoke-")
  os.chdir(workdir)

  detector = ToggleableDetector()
  vesc = FakeVESCController()
  sm = StateMachine(
    sensors=FakeSensors(vesc=vesc),
    vacuum=FakeVacuum(),
    gps=FakeGPS(vesc=vesc),
    vesc_controller=vesc,
    audio_monitor=detector,
  )

  seen = []

  def note():
    if not seen or seen[-1] is not sm.state:
      seen.append(sm.state)

  def tick(count=1):
    for _ in range(count):
      # Note before as well as after: a set_state_callback() between ticks
      # is an operator action, and the state it selected belongs in the
      # sequence even when the next tick leaves it again immediately.
      note()
      sm._tick()
      note()

  def tick_until(predicate, ceiling_s, what):
    deadline = time.monotonic() + ceiling_s
    while not predicate():
      if time.monotonic() > deadline:
        raise AssertionError(
          "%s did not happen within %.0fs (stuck in %s)" % (what, ceiling_s, sm.state.name))
      tick()

  started = time.monotonic()
  failure = None
  try:
    # --- polygon -> path -------------------------------------------------
    sm.set_path_polygon({"polygon_points": POLYGON})
    assert sm.polygon_latlon == POLYGON, "polygon was rejected"
    assert sm.path, "no lawnmower path was generated for the polygon"
    print("path: %d waypoints" % sm.pathfinding_controller.total_waypoints)

    # --- Start Search -> SCANNING ----------------------------------------
    sm.set_state_callback("SETUP")
    tick_until(lambda: sm.state is State.SCANNING, SETUP_CEILING_S, "SETUP -> SCANNING")
    assert sm.pathfinding_controller.is_active, "path following never went active"

    # --- a detector hit and the whole search sequence ---------------------
    detector.above = True
    tick(2)
    detector.above = False
    assert sm.state is State.BACKUP, "a detector hit did not enter BACKUP (state=%s)" % sm.state.name
    backup_at = len(seen) - 1

    tick_until(lambda: sm.state is State.SCANNING, SEQUENCE_CEILING_S,
               "the search sequence returning to SCANNING")
    sequence = seen[backup_at:]
    assert State.STOPPED not in sequence, (
      "the search sequence parked in STOPPED - a driver timed out: %s"
      % " -> ".join(s.name for s in sequence))
    # Four waggle sets and three creeps: CREEP is entered a fourth time,
    # and that entry is the one that ends the sequence without creeping.
    for state, expected in ((State.WAGGLE_LEFT, 4), (State.WAGGLE_RIGHT, 4),
                            (State.WAGGLE_CENTER, 4), (State.CREEP, 4)):
      assert sequence.count(state) == expected, (
        "expected %d x %s in the search sequence, saw %d"
        % (expected, state.name, sequence.count(state)))

    # --- a manual jog runs to completion and parks ------------------------
    sm.set_state_callback("MANUAL_LEFT")
    tick_until(lambda: sm.state is State.STOPPED, JOG_CEILING_S, "the manual jog finishing")

    # --- a websocket reconnect must not disturb the scan ------------------
    # Get back on the path first so the waypoint index is a real one: the
    # bug this guards against reset it to 0 on every browser reconnect.
    controller = sm.pathfinding_controller
    sm.set_state_callback("SCANNING")
    deadline = time.monotonic() + SCAN_CEILING_S
    while controller.current_waypoint_index == 0 and time.monotonic() < deadline:
      tick()
    index_before = controller.current_waypoint_index
    total_before = controller.total_waypoints
    print("waypoint index before the reconnect: %d of %d" % (index_before, total_before))

    sent = []

    def record(event, data, sid=None):
      sent.append((event, data, sid))

    original_send = sm.web_server._send
    sm.web_server._send = record
    try:
      # The web server passes the connecting client's sid through, so the
      # resync lands on that tab only - the others keep their own state.
      sm.sync_client_callback("smoke-sid")
    finally:
      sm.web_server._send = original_send

    assert controller.current_waypoint_index == index_before, (
      "sync_client_callback moved the waypoint index: %d -> %d"
      % (index_before, controller.current_waypoint_index))
    assert controller.total_waypoints == total_before, "sync_client_callback regenerated the path"
    assert controller.is_active, "sync_client_callback deactivated path following"
    assert sm.polygon_latlon == POLYGON, "sync_client_callback changed the polygon"

    events = [event for event, _, _ in sent]
    assert "on_restore_parameters" in events, "the reconnect sent no config/polygon: %s" % events
    assert "on_receive_generated_path" in events, "the reconnect sent no path: %s" % events
    # Sort None-tolerantly: the failure this guards against is a send going
    # out with None instead of the connecting sid, and a bare sorted() would
    # raise TypeError on the mixed set before the assert could say so.
    sids = sorted(set(sid for _, _, sid in sent), key=lambda s: (s is None, s))
    assert sids == ["smoke-sid"], "the reconnect resync was not addressed to the new client: %s" % sids
    for event, data, _ in sent:
      # socketio serialises these for real; a numpy scalar in here would
      # only ever blow up on the bot.
      json.dumps(data)
    print("reconnect sent: %s (all JSON-serialisable)" % ", ".join(events))

  except AssertionError as exc:
    failure = exc
  finally:
    print("states: %s" % " -> ".join(s.name for s in seen))
    os.chdir(HERE)
    shutil.rmtree(workdir, ignore_errors=True)

  elapsed = time.monotonic() - started
  if failure is not None:
    print("SMOKE FAILED after %.1fs: %s" % (elapsed, failure))
    return 1
  print("SMOKE OK in %.1fs" % elapsed)
  return 0


if __name__ == "__main__":
  sys.exit(main())
