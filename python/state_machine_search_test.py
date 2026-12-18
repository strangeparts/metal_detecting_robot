"""Tests for the search sequence and manual drive states in state_machine.py.

state_machine_test.py covers the failsafe, the stuck/timed-out drivers and
the UI plumbing. This file covers the happy path through the metal-found
sequence - BACKUP -> WAGGLE_LEFT -> WAGGLE_RIGHT -> WAGGLE_CENTER -> CREEP,
looping until max_waggle_count sends the robot back to SCANNING - plus the
four manual drive states and the per-state dispatch in _tick_body().

The motion drivers are replaced by a fake that finishes on the first
update(), so each handler call is one completed movement. The drivers'
own physics (PID, deadband, timeout) are covered in vesc_test.py.

Needs python/dev on sys.path for the `arduino` stub package.

    cd python && dev/.venv/bin/python -m unittest state_machine_search_test
"""

import math
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "dev"), HERE):
  if path not in sys.path:
    sys.path.insert(0, path)

from fakes import FakeAudioMonitor, FakeGPS, FakeSensors, FakeVacuum  # noqa: E402
from state_machine import Direction, State, StateMachine  # noqa: E402
from state_machine_test import FakeClock, RecordingVESC, RecordingVacuum  # noqa: E402


class CompletingDriver:
  """A motion driver that reaches its target on the first update().

  Records every start so a test can assert what was commanded; `ticks`
  makes it take that many update() calls before finishing instead.
  """

  def __init__(self, ticks=1):
    self.active = False
    self.timed_out = False
    self.starts = []
    self.ticks = ticks
    self._left = 0

  def _begin(self, kind, value):
    if self.active:
      return
    self.active = True
    self.timed_out = False
    self._left = self.ticks
    self.starts.append((kind, value))

  def start(self, distance_m):
    self._begin("linear", distance_m)

  def start_relative(self, delta_yaw_rad):
    self._begin("relative", delta_yaw_rad)

  def start_heading(self, target_yaw_rad):
    self._begin("heading", target_yaw_rad)

  def update(self):
    if not self.active:
      return True
    self._left -= 1
    if self._left > 0:
      return False
    self.active = False
    return True

  def set_parameters(self, cfg):
    pass


class SearchSequenceTest(unittest.TestCase):

  def setUp(self):
    self.vesc = RecordingVESC()
    self.vacuum = RecordingVacuum()
    self.clock = FakeClock()
    self.sensors = FakeSensors()
    self.sm = StateMachine(
      sensors=self.sensors,
      vacuum=self.vacuum,
      gps=FakeGPS(),
      vesc_controller=self.vesc,
      audio_monitor=FakeAudioMonitor(),
      time_fn=self.clock,
    )
    self.linear = CompletingDriver()
    self.rotation = CompletingDriver()
    self.sm.linear_driver = self.linear
    self.sm.rotation_driver = self.rotation
    self.sm.config_parameters.update({
      "backup_distance_m": -0.75, "creep_distance_m": 0.1,
      "waggle_amplitude_deg": 10.0, "max_waggle_count": 2,
      "detection_cooldown_s": 0.0,
    })
    self.vacuum.calls.clear()

  def heading_enu(self, rad):
    self.sensors.get_imu_heading_enu = lambda: rad

  # --- BACKUP ---------------------------------------------------------

  def test_backup_starts_vacuum_captures_centre_and_advances(self):
    self.heading_enu(0.5)
    self.sm.set_state(State.BACKUP)
    with mock.patch("state_machine.time.time", return_value=4242.0):
      self.sm._handle_backup_state()
    # First tick: motors stopped, vacuum on, reverse commanded, centre captured.
    self.assertEqual(self.linear.starts, [("linear", -0.75)])
    self.assertIn(("on",), self.vacuum.calls)
    self.assertAlmostEqual(self.sm.waggle_center_heading, 0.5)
    # The fake driver finished in the same tick, so we are already waggling.
    self.assertEqual(self.sm.state, State.WAGGLE_LEFT)
    self.assertEqual(self.sm.search_start_time, 0)
    self.assertEqual(self.vesc.calls[-1], ("stop",))

  def test_backup_waits_for_the_driver(self):
    self.linear.ticks = 3
    self.sm.set_state(State.BACKUP)
    self.sm._handle_backup_state()
    self.assertEqual(self.sm.state, State.BACKUP)
    self.assertNotEqual(self.sm.search_start_time, 0)
    self.sm._handle_backup_state()
    self.assertEqual(self.sm.state, State.BACKUP)
    self.assertEqual(len(self.linear.starts), 1, "start() is not re-issued mid-drive")
    self.sm._handle_backup_state()
    self.assertEqual(self.sm.state, State.WAGGLE_LEFT)

  def test_backup_centre_is_wrapped(self):
    self.heading_enu(math.pi + 0.25)
    self.sm.set_state(State.BACKUP)
    self.sm._handle_backup_state()
    self.assertAlmostEqual(self.sm.waggle_center_heading, -math.pi + 0.25)

  # --- WAGGLE ---------------------------------------------------------

  def test_waggle_left_right_centre_targets_and_order(self):
    self.sm.waggle_center_heading = 1.0
    amp = math.radians(10.0)
    self.sm.set_state(State.WAGGLE_LEFT)
    self.sm._handle_waggle_state(Direction.LEFT)
    self.assertEqual(self.sm.state, State.WAGGLE_RIGHT)
    self.sm._handle_waggle_state(Direction.RIGHT)
    self.assertEqual(self.sm.state, State.WAGGLE_CENTER)
    self.sm._handle_waggle_state(Direction.CENTER)
    self.assertEqual(self.sm.state, State.CREEP)
    kinds = [k for k, _ in self.rotation.starts]
    targets = [v for _, v in self.rotation.starts]
    self.assertEqual(kinds, ["heading"] * 3)
    self.assertAlmostEqual(targets[0], 1.0 + amp)
    self.assertAlmostEqual(targets[1], 1.0 - amp)
    self.assertAlmostEqual(targets[2], 1.0)

  def test_waggle_targets_wrap_around_pi(self):
    self.sm.waggle_center_heading = math.pi - 0.01
    self.sm.set_state(State.WAGGLE_LEFT)
    self.sm._handle_waggle_state(Direction.LEFT)
    target = self.rotation.starts[0][1]
    self.assertLess(target, 0.0)
    self.assertAlmostEqual(target, math.pi - 0.01 + math.radians(10.0) - 2 * math.pi)

  def test_waggle_stays_put_while_rotating(self):
    self.rotation.ticks = 2
    self.sm.set_state(State.WAGGLE_RIGHT)
    self.sm._handle_waggle_state(Direction.RIGHT)
    self.assertEqual(self.sm.state, State.WAGGLE_RIGHT)
    self.sm._handle_waggle_state(Direction.RIGHT)
    self.assertEqual(self.sm.state, State.WAGGLE_CENTER)

  def test_unknown_direction_stops_motors(self):
    self.sm.set_state(State.WAGGLE_LEFT)
    self.sm._waggle_yaw("sideways")
    self.assertEqual(self.vesc.calls[-1], ("stop",))
    self.assertEqual(self.rotation.starts, [])
    self.assertEqual(self.sm.state, State.WAGGLE_LEFT)

  # --- CREEP ----------------------------------------------------------

  def test_creep_counts_and_loops_back_to_waggle(self):
    self.sm.set_state(State.CREEP)
    self.sm._handle_creep_state()
    self.assertEqual(self.linear.starts, [("linear", 0.1)])
    self.assertEqual(self.sm.waggle_and_creep_count, 1)
    self.assertEqual(self.sm.state, State.WAGGLE_LEFT)
    self.assertEqual(self.vesc.calls[-1], ("stop",))

  def test_creep_gives_up_after_max_waggle_count(self):
    self.sm.waggle_and_creep_count = 2  # == max_waggle_count
    self.sm.set_state(State.CREEP)
    self.sm._handle_creep_state()
    self.assertEqual(self.sm.state, State.SCANNING)
    self.assertEqual(self.sm.waggle_and_creep_count, 0)
    self.assertIn(("off", False), self.vacuum.calls)
    self.assertEqual(self.linear.starts, [], "no creep once the budget is spent")

  def test_creep_give_up_arms_the_detection_cooldown(self):
    self.sm.config_parameters["detection_cooldown_s"] = 7.5
    self.sm.waggle_and_creep_count = 2
    self.sm.set_state(State.CREEP)
    self.sm._handle_creep_state()
    self.assertEqual(self.sm._detector_ignored_until, self.clock.t + 7.5)

  def test_whole_sequence_end_to_end(self):
    """Metal hit in SCANNING -> backup -> (waggle x3, creep) x max -> SCANNING."""
    self.sm.set_state(State.SCANNING)
    self.sm.audio_monitor.is_above = lambda: True
    self.sm._handle_scanning_state()
    self.assertEqual(self.sm.state, State.BACKUP)
    self.sm.audio_monitor.is_above = lambda: False

    handlers = {
      State.BACKUP: self.sm._handle_backup_state,
      State.WAGGLE_LEFT: lambda: self.sm._handle_waggle_state(Direction.LEFT),
      State.WAGGLE_RIGHT: lambda: self.sm._handle_waggle_state(Direction.RIGHT),
      State.WAGGLE_CENTER: lambda: self.sm._handle_waggle_state(Direction.CENTER),
      State.CREEP: self.sm._handle_creep_state,
    }
    visited = []
    for _ in range(50):
      if self.sm.state == State.SCANNING:
        break
      visited.append(self.sm.state)
      handlers[self.sm.state]()
    self.assertEqual(self.sm.state, State.SCANNING)
    cycle = [State.WAGGLE_LEFT, State.WAGGLE_RIGHT, State.WAGGLE_CENTER, State.CREEP]
    # The budget is checked on entering CREEP, after the creep that spent
    # it has already looped back to WAGGLE_LEFT - so the robot does
    # max_waggle_count creeps but max_waggle_count + 1 waggle sets.
    self.assertEqual(visited, [State.BACKUP] + cycle * 3)
    self.assertEqual(len(self.rotation.starts), 9)
    self.assertEqual(len(self.linear.starts), 1 + 2)
    self.assertEqual(self.vacuum.calls[-1], ("off", False))

  # --- manual states ----------------------------------------------------

  def test_manual_drive_forward_and_backward(self):
    self.sm.set_state(State.MANUAL_FORWARD)
    self.sm._handle_manual_drive_state(distance=1.5)
    self.assertEqual(self.sm.state, State.STOPPED)
    self.sm.set_state(State.MANUAL_BACKWARD)
    self.sm._handle_manual_drive_state(distance=-1.5)
    self.assertEqual(self.sm.state, State.STOPPED)
    self.assertEqual(self.linear.starts, [("linear", 1.5), ("linear", -1.5)])

  def test_manual_drive_holds_state_until_done(self):
    self.linear.ticks = 2
    self.sm.set_state(State.MANUAL_FORWARD)
    self.sm._handle_manual_drive_state(distance=1.0)
    self.assertEqual(self.sm.state, State.MANUAL_FORWARD)
    self.sm._handle_manual_drive_state(distance=1.0)
    self.assertEqual(self.sm.state, State.STOPPED)

  def test_manual_rotate_degrees_and_radians(self):
    self.sm.set_state(State.MANUAL_LEFT)
    self.sm._handle_manual_rotate_state(angle_yaw_degrees=20)
    self.assertEqual(self.sm.state, State.STOPPED)
    self.sm.set_state(State.MANUAL_RIGHT)
    self.sm._handle_manual_rotate_state(angle_yaw_radians=-0.3)
    self.assertEqual(self.sm.state, State.STOPPED)
    self.assertEqual(self.rotation.starts[0][0], "relative")
    self.assertAlmostEqual(self.rotation.starts[0][1], math.radians(20))
    self.assertEqual(self.rotation.starts[1], ("relative", -0.3))

  def test_manual_rotate_without_an_angle_raises(self):
    with self.assertRaises(ValueError):
      self.sm._handle_manual_rotate_state()

  # --- helpers ----------------------------------------------------------

  def test_wrap_to_pi_and_angle_diff(self):
    self.assertAlmostEqual(self.sm.wrap_to_pi(2 * math.pi + 0.1), 0.1)
    self.assertAlmostEqual(self.sm.wrap_to_pi(math.pi), -math.pi)
    self.assertAlmostEqual(self.sm.angle_diff(0.1, -0.1), 0.2)
    self.assertAlmostEqual(self.sm.angle_diff(-3.0, 3.0), 2 * math.pi - 6.0)


class TickDispatchTest(unittest.TestCase):
  """_tick_body() routes to exactly one handler per state."""

  def setUp(self):
    self.sm = StateMachine(
      sensors=FakeSensors(), vacuum=FakeVacuum(), gps=FakeGPS(),
      vesc_controller=RecordingVESC(), audio_monitor=FakeAudioMonitor(),
      time_fn=FakeClock(),
    )
    self.sm.linear_driver = CompletingDriver()
    self.sm.rotation_driver = CompletingDriver()
    self.sm.config_parameters["manual_drive_distance"] = 2.0
    self.sm.config_parameters["manual_turn_angle"] = 15.0
    # Skip telemetry/navigation and let the failsafe through.
    for name in ("update_position_tracking", "_run_navigation_calculations", "_update_watchdog"):
      patcher = mock.patch.object(self.sm, name)
      patcher.start()
      self.addCleanup(patcher.stop)
    patcher = mock.patch.object(self.sm, "_enforce_motion_failsafe", return_value=True)
    patcher.start()
    self.addCleanup(patcher.stop)

  def _dispatch(self, state):
    names = ["_handle_stopped_state", "_handle_setup_state", "_handle_scanning_state",
             "_handle_backup_state", "_handle_waggle_state", "_handle_creep_state",
             "_handle_manual_drive_state", "_handle_manual_rotate_state"]
    mocks = {}
    for n in names:
      p = mock.patch.object(self.sm, n)
      mocks[n] = p.start()
      self.addCleanup(p.stop)
    self.sm.set_state(state)
    self.sm._tick_body()
    called = {n: m.call_args for n, m in mocks.items() if m.called}
    self.assertEqual(len(called), 1, f"{state}: {called}")
    return called

  def test_each_state_reaches_its_handler(self):
    expect = {
      State.STOPPED: ("_handle_stopped_state", mock.call()),
      State.SETUP: ("_handle_setup_state", mock.call()),
      State.SCANNING: ("_handle_scanning_state", mock.call()),
      State.BACKUP: ("_handle_backup_state", mock.call()),
      State.WAGGLE_LEFT: ("_handle_waggle_state", mock.call(Direction.LEFT)),
      State.WAGGLE_RIGHT: ("_handle_waggle_state", mock.call(Direction.RIGHT)),
      State.WAGGLE_CENTER: ("_handle_waggle_state", mock.call(Direction.CENTER)),
      State.CREEP: ("_handle_creep_state", mock.call()),
      State.MANUAL_FORWARD: ("_handle_manual_drive_state", mock.call(distance=2.0)),
      State.MANUAL_BACKWARD: ("_handle_manual_drive_state", mock.call(distance=-2.0)),
      State.MANUAL_LEFT: ("_handle_manual_rotate_state", mock.call(angle_yaw_degrees=15.0)),
      State.MANUAL_RIGHT: ("_handle_manual_rotate_state", mock.call(angle_yaw_degrees=-15.0)),
    }
    self.assertEqual(set(expect), set(State), "every State needs a dispatch expectation")
    for state, (name, call) in expect.items():
      with self.subTest(state=state):
        called = self._dispatch(state)
        self.assertEqual(called, {name: call})

  def test_failsafe_veto_skips_the_handler(self):
    self.sm._enforce_motion_failsafe.return_value = False
    with mock.patch.object(self.sm, "_handle_scanning_state") as h:
      self.sm.set_state(State.SCANNING)
      self.sm._tick_body()
    h.assert_not_called()


if __name__ == "__main__":
  unittest.main()
