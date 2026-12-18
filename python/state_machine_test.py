"""Integration tests for StateMachine's motion failsafe and pose handling.

These build a real StateMachine against the dev fakes, so the logic under
test is the production code path. That needs python/dev on sys.path: it
supplies the `arduino` stub package that web_server imports, which is not
importable on a laptop otherwise. Without the shim below this module cannot
be collected at all, which is why state_machine had no tests before.

Run these with python/dev/.venv, which is the only interpreter in the repo
with the third-party deps (pymap3d and friends) installed:

    cd python && dev/.venv/bin/python -m unittest state_machine_test

The imports below are deliberately NOT guarded. A skipIf on an ImportError
would report a suite that never ran as a green "OK (skipped=N)", exit 0 -
and since this repo has no CI, that green would be the only thing anyone
looked at. An unimportable suite should be loud.
"""

import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "dev"), HERE):
  if path not in sys.path:
    sys.path.insert(0, path)

from fakes import FakeAudioMonitor, FakeGPS, FakeSensors, FakeVacuum
from state_machine import DRIVER_RTCM_BUDGET_S, Direction, State, StateMachine
from vesc import DriveLinearDistance, RotateToYaw


# A ~22 m x 21 m square on the Dinosaur Park-n-Ride lot in Golden; ~900 waypoints at the default
# 0.5 m spacing / 1.0 m interval, well under MAX_ESTIMATED_WAYPOINTS.
SQUARE = [[39.701, -105.2042], [39.7012, -105.2042], [39.7012, -105.20395], [39.701, -105.20395]]


class FakeClock:

  def __init__(self):
    self.t = 1000.0

  def __call__(self):
    return self.t

  def advance(self, seconds):
    self.t += seconds


class RecordingVESC:
  """FakeVESCController that records what was commanded, in order.

  Its wheels never move: distance_travelled_since_last_sample() always
  reports zero, which is what a stuck robot or a frozen tachometer looks
  like to the drivers.
  """

  def __init__(self):
    self._params = {}
    self.calls = []

  def stop(self):
    self.calls.append(("stop",))

  def release(self):
    self.calls.append(("release",))

  def set_speed_m_per_s(self, speed_left, speed_right):
    self.calls.append(("speed", speed_left, speed_right))

  def distance_travelled_since_last_sample(self):
    return 0.0, 0.0

  def set_parameters(self, params):
    self._params = dict(params)

  @property
  def drive_commands(self):
    return [c for c in self.calls if c[0] == "speed" and (c[1] or c[2])]


class RecordingVacuum:
  """FakeVacuum that records every call, including the force flag.

  `raises` makes turn_off_vacuum fail the way a wedged Bridge would; the
  call is recorded first, so a test can still see that it was attempted.
  """

  def __init__(self, raises=None):
    self.calls = []
    self.raises = raises

  def turn_on_vacuum(self):
    self.calls.append(("on",))

  def turn_off_vacuum(self, force=False):
    self.calls.append(("off", force))
    if self.raises is not None:
      raise self.raises


class MotionFailsafeIntegrationTest(unittest.TestCase):

  def setUp(self):
    self.vesc = RecordingVESC()
    self.clock = FakeClock()
    self.sm = StateMachine(
      sensors=FakeSensors(),
      vacuum=FakeVacuum(),
      gps=FakeGPS(),
      vesc_controller=self.vesc,
      audio_monitor=FakeAudioMonitor(),
      time_fn=self.clock,
    )
    # set_path_polygon persists to disk; keep that out of the repo dir.
    fd, self._save_file = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    os.unlink(self._save_file)
    self.addCleanup(lambda: os.path.exists(self._save_file) and os.unlink(self._save_file))
    self.sm.parameters_save_file = self._save_file
    # Pretend a tick already ran and produced a usable pose + a steering
    # command, so tests only vary the thing they are about.
    self.sm._pose_snapshot = (39.701, -105.2042, 0.0, 1.0, 2.0)
    self.sm._last_navigation_output = {"status": "ok", "v_L": 0.2, "v_R": 0.2}
    self.healthy = {
      "do_gps": True, "do_imu": True, "imu_dead": False,
      "fix_t": 3, "acc": 0.02, "pvt_age_ms": 200,
    }

  def feed(self, pose_valid=True, ticks=1, **overrides):
    """Run the watchdog for `ticks` ticks of sensor data."""
    gnss = dict(self.healthy)
    gnss.update(overrides)
    for _ in range(ticks):
      self.sm.motion_watchdog.update(pose_valid=pose_valid, gnss_data=gnss)

  # --- the happy path ---------------------------------------------------

  def test_healthy_scanning_drives(self):
    self.sm.set_state(State.SCANNING)
    self.feed()
    assert self.sm._enforce_motion_failsafe() is True
    self.sm._handle_scanning_state()
    assert self.vesc.drive_commands, "healthy tick should command the motors"

  # --- the core failsafe behaviour --------------------------------------

  def test_lost_pose_stops_instead_of_coasting(self):
    """The regression this whole failsafe exists for.

    Not sending a command leaves the VESC on its last setpoint, so a bad
    tick must command a stop rather than simply skipping.
    """
    self.sm.set_state(State.SCANNING)
    self.sm._pose_snapshot = None
    self.feed(pose_valid=False)
    self.sm.motion_watchdog._bad_since["pose"] -= 5.0  # age past the grace
    self.feed(pose_valid=False)

    assert self.sm._enforce_motion_failsafe() is False
    assert ("stop",) in self.vesc.calls, "must actively stop, not just skip"
    assert not self.vesc.drive_commands

  def test_transient_fault_stays_in_scanning(self):
    """Hold position, do not change state, so scanning self-resumes."""
    self.sm.set_state(State.SCANNING)
    self.feed(pose_valid=False)
    self.sm.motion_watchdog._bad_since["pose"] -= 5.0
    self.feed(pose_valid=False)
    self.sm._enforce_motion_failsafe()
    assert self.sm.state == State.SCANNING

  def test_autonomy_resumes_when_the_fix_returns(self):
    self.sm.set_state(State.SCANNING)
    self.feed(pose_valid=False)
    self.sm.motion_watchdog._bad_since["pose"] -= 5.0
    self.feed(pose_valid=False)
    assert self.sm._enforce_motion_failsafe() is False

    self.feed(pose_valid=True)
    self.sm._last_navigation_output = {"status": "ok", "v_L": 0.2, "v_R": 0.2}
    assert self.sm._enforce_motion_failsafe() is True

  def test_bad_accuracy_blocks_path_following(self):
    self.sm.set_state(State.SCANNING)
    self.feed(acc=0.60)  # over the 0.50 m default limit
    self.sm.motion_watchdog._bad_since["accuracy"] -= 10.0
    self.feed(acc=0.60)
    assert self.sm._enforce_motion_failsafe() is False
    assert ("stop",) in self.vesc.calls

  # --- latched faults ---------------------------------------------------

  def test_wedged_imu_forces_stopped(self):
    self.sm.set_state(State.SCANNING)
    self.feed(imu_dead=True)
    self.sm._enforce_motion_failsafe()
    assert self.sm.state == State.STOPPED

  def test_wedged_imu_blocks_manual_driving_too(self):
    """A wedged IMU latches manual driving off too, not just autonomy.

    MANUAL_FORWARD's yaw-hold genuinely needs the IMU. Manual rotate does
    not (start_relative is encoder-only) but is inhibited anyway; see the
    motion_watchdog module docstring.
    """
    self.sm.set_state(State.MANUAL_FORWARD)
    self.feed(imu_dead=True)
    self.sm._enforce_motion_failsafe()
    assert self.sm.state == State.STOPPED

  def test_stopped_handler_safes_the_robot_after_a_latch(self):
    self.sm.set_state(State.SCANNING)
    self.feed(imu_dead=True)
    assert self.sm._enforce_motion_failsafe() is True  # falls through to STOPPED
    self.sm._handle_stopped_state()
    assert ("release",) in self.vesc.calls

  def test_stopped_releases_the_motors_instead_of_holding_zero_rpm(self):
    """Holding 0 RPM every tick makes unloaded wheels hunt (bench, 2026-12-01)."""
    self.sm.set_state(State.STOPPED)
    self.vesc.calls.clear()
    self.sm._handle_stopped_state()
    assert ("release",) in self.vesc.calls
    assert ("stop",) not in self.vesc.calls

  # --- manual recovery must survive a GNSS fault ------------------------

  def test_gnss_fault_does_not_block_manual_recovery(self):
    """Losing the fix must not strand the operator with an undriveable robot."""
    self.sm.set_state(State.MANUAL_FORWARD)
    self.feed(pose_valid=False)
    self.sm.motion_watchdog._bad_since["pose"] -= 5.0
    self.feed(pose_valid=False)
    assert self.sm._enforce_motion_failsafe() is True
    assert self.sm.state == State.MANUAL_FORWARD

  # --- pre-existing #79 behaviour, now pinned ---------------------------

  def test_navigation_skipped_without_a_pose_snapshot(self):
    self.sm._pose_snapshot = None
    assert self.sm._run_navigation_calculations(state_name="scanning") is None
    assert self.sm._last_navigation_output is None

  def test_scanning_issues_no_command_without_navigation_output(self):
    self.sm.set_state(State.SCANNING)
    self.sm._last_navigation_output = None
    self.sm._handle_scanning_state()
    assert not self.vesc.drive_commands
    assert ("stop",) in self.vesc.calls, "no output must stop, not coast"

  # --- path completion must not coast (found by this suite) -------------

  def test_path_completion_stops_and_returns_to_stopped(self):
    """compute() reports path_complete with zero speeds; they must be applied.

    Before this fix only the "ok" branch commanded anything, so finishing a
    lawnmower pattern left the VESCs on their last non-zero setpoint and the
    robot drove on past the end of its path.
    """
    self.sm.set_state(State.SCANNING)
    self.sm._last_navigation_output = {
      "status": "path_complete", "v_L": 0.0, "v_R": 0.0}
    self.sm._handle_scanning_state()
    assert ("stop",) in self.vesc.calls
    assert self.sm.state == State.STOPPED

  def test_unknown_navigation_status_stops(self):
    self.sm.set_state(State.SCANNING)
    self.sm._last_navigation_output = {"status": "something_new"}
    self.sm._handle_scanning_state()
    assert ("stop",) in self.vesc.calls

  def test_inactive_controller_clears_stale_output(self):
    """A completed path must not leave last tick's command lying around."""
    self.sm._last_navigation_output = {"status": "ok", "v_L": 0.2, "v_R": 0.2}
    self.sm.pathfinding_controller = None
    assert self.sm._run_navigation_calculations(state_name="scanning") is None
    assert self.sm._last_navigation_output is None

  def test_failsafe_state_reaches_the_web_payload(self):
    """Pin the **status() splat in the position payload, not status() itself.

    Asserting on status()'s return value is a dict checked against itself:
    it stays green even if nothing ever forwards it to the web server.
    """
    self.feed()
    sent = {}
    self.sm.web_server.show_robot_position = lambda d: sent.update(d)
    self.sm.update_position_tracking()
    assert sent, "update_position_tracking sent no payload at all"
    for key in ("failsafe_enabled", "motion_allowed", "autonomy_allowed",
                "failsafe_latched", "failsafe_reason", "failsafe_faults",
                "failsafe_pending"):
      assert key in sent, "%s never reached the web payload" % key

  def test_the_robot_state_reaches_the_web_payload(self):
    """The web UI's state pill reads it from here when the mic is down."""
    self.feed()
    sent = {}
    self.sm.web_server.show_robot_position = lambda d: sent.update(d)
    self.sm.state = State.SCANNING
    self.sm.update_position_tracking()
    assert sent.get("robot_state") == "SCANNING"

  def test_a_fault_inside_its_grace_is_visible_as_pending(self):
    """The grace window is the only one where the operator can act early.

    A signal reaches failsafe_faults only after its grace elapses, and by
    then autonomy is already inhibited - so without failsafe_pending there
    is no state in which the UI can show a fault developing.
    """
    self.feed(acc=0.60)  # bad, but the grace has not elapsed yet
    wd = self.sm.motion_watchdog
    assert wd.autonomy_allowed is True, "should still be inside the grace"
    assert wd.status()["failsafe_faults"] == []
    assert "accuracy" in wd.status()["failsafe_pending"]

    wd._bad_since["accuracy"] -= 10.0
    self.feed(acc=0.60)
    assert wd.autonomy_allowed is False
    assert "accuracy" in wd.status()["failsafe_faults"]
    assert "accuracy" not in wd.status()["failsafe_pending"], \
      "a tripped signal must not also report as pending"

    self.feed()  # recovered
    assert wd.status()["failsafe_pending"] == []
    assert wd.status()["failsafe_faults"] == []

  def test_path_complete_survives_a_transient_fault(self):
    """Losing the fix on the completion tick must not wedge SCANNING.

    compute() goes inactive when it emits path_complete, so nothing can
    re-emit it on a later tick. If the failsafe discards it, the machine
    sits in SCANNING with a finished path until someone intervenes - and
    the edge of the polygon, where the path ends, is exactly where the fix
    is most likely to drop.
    """
    self.sm.set_state(State.SCANNING)
    self.feed(pose_valid=False)
    self.sm.motion_watchdog._bad_since["pose"] -= 5.0
    self.feed(pose_valid=False)
    assert self.sm.motion_watchdog.autonomy_allowed is False

    self.sm._last_navigation_output = {"status": "path_complete",
                                       "v_L": 0.0, "v_R": 0.0}
    # The failsafe parks it itself; the scanning handler never runs.
    assert self.sm._enforce_motion_failsafe() is False

    assert self.sm.state == State.STOPPED
    assert ("stop",) in self.vesc.calls
    assert not self.vesc.drive_commands

  def test_path_complete_during_a_fault_does_not_divert_to_backup(self):
    """Completion must park, even with the metal detector screaming.

    _handle_scanning_state() checks the detector before it looks at the
    navigation status, so delegating to it here would transition to BACKUP -
    and BACKUP is not covered by the autonomy guard, so the autonomous
    backup/waggle/creep sequence would resume on the exact tick we decided
    autonomy was unsafe.
    """
    self.sm.audio_monitor.is_above = lambda: True
    self.sm.set_state(State.SCANNING)
    self.feed(pose_valid=False)
    self.sm.motion_watchdog._bad_since["pose"] -= 5.0
    self.feed(pose_valid=False)
    assert self.sm.motion_watchdog.autonomy_allowed is False

    self.sm._last_navigation_output = {"status": "path_complete",
                                       "v_L": 0.0, "v_R": 0.0}
    assert self.sm._enforce_motion_failsafe() is False
    assert self.sm.state == State.STOPPED, "diverted to BACKUP under a fault"
    assert not self.vesc.drive_commands

  # --- operator recovery ------------------------------------------------

  def test_operator_can_clear_the_latch(self):
    """Without this the only recovery from a wedged IMU is SSH + restart."""
    self.sm.set_state(State.MANUAL_FORWARD)
    self.feed(imu_dead=True)
    assert self.sm._enforce_motion_failsafe() is True
    assert self.sm.state == State.STOPPED
    assert self.sm.motion_watchdog.motion_allowed is False

    self.sm.clear_motion_latch_callback()
    assert self.sm.motion_watchdog.motion_allowed is True

  def test_clearing_the_latch_does_not_override_a_still_dead_imu(self):
    """Clearing is an assertion that the hardware recovered, not a mute."""
    self.feed(imu_dead=True)
    self.sm.clear_motion_latch_callback()
    assert self.sm.motion_watchdog.motion_allowed is True

    self.feed(imu_dead=True)  # Arduino still reporting it dead
    assert self.sm.motion_watchdog.motion_allowed is False

  # --- parameter plumbing -----------------------------------------------

  def test_ui_parameter_change_reaches_the_watchdog(self):
    self.sm.set_unified_parameters_callback({"failsafe_max_pos_err_m": "0.6"})
    assert self.sm.motion_watchdog._params["failsafe_max_pos_err_m"] == 0.6

  def test_restored_parameters_reach_the_watchdog(self):
    """restore_parameters_callback runs on every websocket connect.

    Without its own fan-out the UI shows the restored value while the
    watchdog keeps enforcing whatever __init__ gave it - and for
    failsafe_enabled that means an operator can believe they turned the
    failsafe off while it is still latching them off.
    """
    saved = {"config_parameters": dict(self.sm.config_parameters)}
    saved["config_parameters"]["failsafe_max_pos_err_m"] = 0.6
    saved["config_parameters"]["failsafe_enabled"] = 0

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
      json.dump(saved, fh)
      self.sm.parameters_save_file = fh.name
    self.addCleanup(os.unlink, fh.name)

    self.sm.restore_parameters_callback()

    assert self.sm.motion_watchdog._params["failsafe_max_pos_err_m"] == 0.6
    assert self.sm.motion_watchdog.enabled is False

  # --- track width reaches the rotation driver ---------------------------

  def restore_config(self, **overrides):
    saved = {"config_parameters": dict(self.sm.config_parameters)}
    saved["config_parameters"].update(overrides)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
      json.dump(saved, fh)
      self.sm.parameters_save_file = fh.name
    self.addCleanup(os.unlink, fh.name)
    self.sm.restore_parameters_callback()

  # --- metal detection mode ---------------------------------------------

  def test_detection_starts_in_beep_mode_on_the_beep_threshold(self):
    """Applied in __init__, so a bot with no save file still detects by tone."""
    monitor = self.sm.audio_monitor
    assert (monitor.mode, monitor.threshold) == ("beep", 7.0)

  def test_mode_and_thresholds_follow_parameter_changes(self):
    monitor = self.sm.audio_monitor
    self.sm.set_unified_parameters_callback({"beep_threshold_db": "9.5"})
    assert (monitor.mode, monitor.threshold) == ("beep", 9.5)
    # The loudness threshold is kept for loudness mode, not used in beep mode.
    self.sm.set_unified_parameters_callback({"audio_threshold": "17000"})
    assert monitor.threshold == 9.5
    self.sm.set_unified_parameters_callback({"audio_detection_mode": "peak"})
    assert (monitor.mode, monitor.threshold) == ("peak", 17000.0)

  def test_restored_save_without_the_new_keys_detects_by_beep(self):
    """The bot's saved_parameters.json predates the mode: its old loudness
    threshold restores, but detection still uses the beep default."""
    saved = dict(self.sm.config_parameters)
    del saved["audio_detection_mode"], saved["beep_threshold_db"]
    saved["audio_threshold"] = 17000.0
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
      json.dump({"config_parameters": saved}, fh)
      self.sm.parameters_save_file = fh.name
    self.addCleanup(os.unlink, fh.name)

    self.sm.restore_parameters_callback()

    assert (self.sm.audio_monitor.mode, self.sm.audio_monitor.threshold) == ("beep", 7.0)

  def test_restored_loudness_mode_survives_a_restart(self):
    """A save made in loudness mode comes back in loudness mode, on its
    loudness threshold - even though __init__ first applied the beep default."""
    self.sm.set_unified_parameters_callback({"audio_detection_mode": "beep"})
    saved = dict(self.sm.config_parameters, audio_detection_mode="peak", audio_threshold=17000.0)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
      json.dump({"config_parameters": saved}, fh)
      self.sm.parameters_save_file = fh.name
    self.addCleanup(os.unlink, fh.name)

    self.sm.restore_parameters_callback()

    assert (self.sm.audio_monitor.mode, self.sm.audio_monitor.threshold) == ("peak", 17000.0)

  def test_detect_metals_reaches_the_monitor(self):
    assert self.sm.audio_monitor.reject_ferrous is True  # non_ferrous by default
    self.sm.set_unified_parameters_callback({"detect_metals": "all"})
    assert self.sm.audio_monitor.reject_ferrous is False
    self.sm.set_unified_parameters_callback({"detect_metals": "bogus"})
    assert self.sm.audio_monitor.reject_ferrous is True

  def test_tone_event_settings_and_debounce_reach_the_monitor(self):
    monitor = self.sm.audio_monitor
    assert monitor.tone_event_params == dict(margin_db=0.0, lockout_s=1.0, gap_s=0.25,
                                             coin_min_s=0.2, iron_min_s=0.2)
    self.sm.set_unified_parameters_callback({
      "ferrous_lockout_s": "0.75", "ferrous_tone_margin_db": "3", "tone_event_gap_s": "0.5",
      "coin_min_tone_s": "0.3", "iron_min_tone_s": "0.4", "detection_debounce_s": "0.5"})
    assert monitor.tone_event_params == dict(margin_db=3.0, lockout_s=0.75, gap_s=0.5,
                                             coin_min_s=0.3, iron_min_s=0.4)
    assert monitor.min_event_interval == 0.5

  def test_detection_min_chunks_reaches_the_monitor(self):
    assert self.sm.audio_monitor.min_chunks_above == 2
    self.sm.set_unified_parameters_callback({"detection_min_chunks": "3"})
    assert self.sm.audio_monitor.min_chunks_above == 3

  def test_unknown_mode_falls_back_to_beep(self):
    with self.assertLogs("state_machine", level="WARNING"):
      self.sm.set_unified_parameters_callback({"audio_detection_mode": "loud"})
    assert self.sm.audio_monitor.mode == "beep"

  def test_rotation_driver_starts_on_the_configured_track_width(self):
    assert self.sm.rotation_driver.track_width_m == self.sm.config_parameters["track_width"]

  def test_restored_track_width_reaches_the_rotation_driver(self):
    """A saved width that differs from the TRACK_WIDTH seed has to win.

    Before this, path following used the saved width and turns kept the
    module constant, so tuning the UI field moved one and not the other.
    """
    self.restore_config(track_width=0.61)
    assert self.sm.rotation_driver.track_width_m == 0.61
    assert self.sm.pathfinding_controller.params.track_width == 0.61

  def test_ui_track_width_reaches_the_rotation_driver(self):
    self.sm.set_unified_parameters_callback({"track_width": "0.6"})
    assert self.sm.rotation_driver.track_width_m == 0.6
    assert self.sm.pathfinding_controller.params.track_width == 0.6

  def test_ui_track_width_changes_a_manual_turn(self):
    """MANUAL_LEFT / MANUAL_RIGHT estimate yaw from wheel odometry alone."""
    driver = self.sm.rotation_driver
    driver.time_fn = self.clock
    self.vesc.distance_travelled_since_last_sample = lambda: (-0.03, 0.03)

    self.sm.set_unified_parameters_callback({"track_width": "0.5"})
    driver.start_relative(math.pi / 2)
    self.clock.advance(0.05)
    assert driver.update() is False
    assert math.isclose(driver.yaw_est, 0.06 / 0.5)

  def test_ui_rejects_a_non_positive_track_width_for_turns(self):
    self.sm.set_unified_parameters_callback({"track_width": "0"})
    assert self.sm.rotation_driver.track_width_m == 0.583

  def test_dead_parameters_are_gone(self):
    """Config keys the UI showed but nothing read.

    heading_tolerance was for an align-heading step the waypoint controller
    does not have, manual_drive_time predates the distance-based jogs, and
    drive_set_current was assigned to an attribute nothing calls. A knob
    that does nothing is worse than a missing one: the operator turns it,
    watches the robot not change, and mistrusts the panel that does work.
    """
    assert "heading_tolerance" not in self.sm.config_parameters
    assert "manual_drive_time" not in self.sm.config_parameters
    assert "drive_set_current" not in self.sm.config_parameters

  def test_a_stale_saved_key_restores_cleanly(self):
    """A robot whose saved_parameters.json predates those removals.

    The file on the bot still holds heading_tolerance. It has to merge in
    and be ignored, not break the restore - which would take the rest of
    the saved config down with it, since restore_parameters_callback
    swallows the exception and logs.
    """
    saved = {"config_parameters": dict(self.sm.config_parameters)}
    saved["config_parameters"]["heading_tolerance"] = 0.1
    saved["config_parameters"]["dt_max"] = 0.3

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
      json.dump(saved, fh)
      self.sm.parameters_save_file = fh.name
    self.addCleanup(os.unlink, fh.name)

    self.sm.restore_parameters_callback()

    # The fan-out past the update() ran, so the whole restore completed.
    assert self.sm.config_parameters["dt_max"] == 0.3
    assert self.sm.linear_driver.dt_max == 0.3
    assert self.sm.rotation_driver.dt_max == 0.3
    # The stale key rides along in the dict, unread by anything.
    assert self.sm.config_parameters["heading_tolerance"] == 0.1

  # --- the control loop must not die ------------------------------------

  def test_control_loop_error_stops_motors_and_parks(self):
    """A Bridge timeout in a handler used to unwind run() and kill the process.

    The sketch keeps the VESCs alive at their last setpoint, so a dead
    Python is a runaway robot until the container restarts.
    """
    def boom():
      raise RuntimeError("Bridge timeout")
    self.sm.set_state(State.SCANNING)
    self.sm._handle_scanning_state = boom
    self.sm.linear_driver.active = True

    self.sm._guarded_tick()  # must not raise

    assert self.sm.state == State.STOPPED
    assert ("stop",) in self.vesc.calls
    assert self.sm.linear_driver.active is False

  def run_until_exit(self):
    """Run the control loop, exiting on the first tick the way SIGTERM does.

    Records only what run() did, by clearing the log in the run_threaded
    stub - which run() calls first. Asserting on calls[-1] instead would
    be vacuous: run() stops the motors once at startup, before the try, so
    a trailing ("stop",) is there whether or not the finally ever ran.
    """
    def leave():
      raise SystemExit(0)

    def start_web_server():
      self.vesc.calls.clear()
      self.sm.vacuum.calls.clear()

    self.sm.web_server.run_threaded = start_web_server
    self.sm._tick = leave
    with self.assertRaises(SystemExit):
      self.sm.run()

  def test_run_stops_motors_on_exit(self):
    """SystemExit (SIGTERM via main.py) must unwind through a motor stop.

    Two stops: one before the loop, one from the finally. Drop the
    finally and this is a single ("stop",) and the test fails, which is
    the whole point of it.
    """
    self.sm.vacuum = RecordingVacuum()
    self.run_until_exit()
    assert self.vesc.calls == [("stop",), ("stop",)]

  def test_run_clears_the_vacuum_relay_at_startup_and_on_exit(self):
    """The relay is latched and has no dead-man, so a process that died
    with it energized leaves it running - and the fresh Vacuum believes
    it is off, so every ordinary turn_off_vacuum() (the UI's STOPPED
    button included) is a no-op. Both calls must be forced."""
    self.sm.vacuum = RecordingVacuum()
    self.run_until_exit()
    assert self.sm.vacuum.calls == [("off", True), ("off", True)]

  def test_startup_vacuum_failure_does_not_stop_the_loop(self):
    """A wedged Bridge must not crash-loop the container at startup."""
    self.sm.vacuum = RecordingVacuum(raises=RuntimeError("Bridge timeout"))
    self.run_until_exit()
    # Startup and the finally both tried, and run() still reached its
    # exit rather than dying on the relay.
    assert self.sm.vacuum.calls == [("off", True), ("off", True)]

  def test_startup_motor_stop_failure_does_not_stop_the_loop(self):
    """A Bridge that is not answering at startup raised out of run() before
    the loop ever started, and the container exited for good."""
    real_stop = self.vesc.stop
    attempts = []

    def stop_fails_once():
      attempts.append(1)
      if len(attempts) == 1:
        raise TimeoutError("Request 'setRPM' timed out after 10s")
      real_stop()

    self.vesc.stop = stop_fails_once
    self.sm.vacuum = RecordingVacuum()
    self.sm._tick = lambda: (_ for _ in ()).throw(SystemExit(0))
    self.sm.web_server.run_threaded = lambda: None
    with self.assertRaises(SystemExit):
      self.sm.run()
    # The startup stop failed, run() still reached the loop, and the exit
    # path stopped the motors.
    assert len(attempts) == 2

  def test_guarded_tick_scanning_drives(self):
    """End to end: a real tick with a real path commands the motors."""
    self.sm.set_path_polygon({"polygon_points": SQUARE})
    self.sm.set_state(State.SCANNING)
    self.sm._guarded_tick()
    assert self.vesc.drive_commands, "healthy scanning tick should drive"
    assert self.sm.state == State.SCANNING

  # --- stuck drivers time out instead of running forever ----------------

  def stuck_linear_driver(self):
    driver = DriveLinearDistance(self.vesc, get_yaw=lambda: 0.0, time_fn=self.clock)
    driver.set_parameters(self.sm.config_parameters)  # linear_timeout_s = 30
    self.sm.linear_driver = driver
    return driver

  def frozen_rotation_driver(self):
    driver = RotateToYaw(self.vesc, track_width_m=0.583, get_yaw=lambda: 0.0, time_fn=self.clock)
    driver.set_parameters(self.sm.config_parameters)  # rot_timeout_s = 30
    self.sm.rotation_driver = driver
    return driver

  def test_stuck_manual_drive_times_out_into_stopped(self):
    driver = self.stuck_linear_driver()
    self.sm.set_state(State.MANUAL_FORWARD)
    self.sm._handle_manual_drive_state(distance=1.0)
    assert self.sm.state == State.MANUAL_FORWARD
    assert driver.active

    self.clock.advance(31.0)
    self.sm._handle_manual_drive_state(distance=1.0)

    assert self.sm.state == State.STOPPED
    assert driver.timed_out
    assert self.vesc.calls[-1] == ("stop",)

  def test_stuck_backup_times_out_into_stopped(self):
    driver = self.stuck_linear_driver()
    self.sm.set_state(State.BACKUP)
    self.sm._handle_backup_state()
    assert self.sm.state == State.BACKUP

    self.clock.advance(31.0)
    self.sm._handle_backup_state()

    assert self.sm.state == State.STOPPED, "must not advance to WAGGLE_LEFT"
    assert driver.timed_out

  def test_stuck_waggle_parks_instead_of_advancing(self):
    """A frozen IMU heading never closes the error: without a timeout the
    robot spins at w_max until E-STOP. It must park, not move on to the
    next waggle (which would spin on the same frozen heading)."""
    driver = self.frozen_rotation_driver()
    self.sm.waggle_center_heading = 0.0
    self.sm.set_state(State.WAGGLE_LEFT)
    self.sm._handle_waggle_state(Direction.LEFT)
    assert self.sm.state == State.WAGGLE_LEFT

    self.clock.advance(31.0)
    self.sm._handle_waggle_state(Direction.LEFT)

    assert self.sm.state == State.STOPPED
    assert driver.timed_out

  def test_long_driver_run_refreshes_telemetry(self):
    """Telemetry (and so the watchdog) is normally skipped while a driver
    runs. A driver that runs long gets it back once a second, so a
    mid-waggle IMU wedge can still latch and the UI marker keeps moving."""
    refreshes = []
    self.sm.update_position_tracking = lambda: refreshes.append(self.clock.t)
    self.sm.set_state(State.MANUAL_FORWARD)  # the real linear driver stays active (wheels stuck)

    self.sm._guarded_tick()          # t=1000.0: idle tick (telemetry), then the handler starts the driver
    self.clock.advance(1.0)
    self.sm._guarded_tick()          # t=1001.0: driver seen active; the pacing clock starts here
    self.clock.advance(1.0)
    self.sm._guarded_tick()          # t=1002.0: 1.0 s in, under DRIVER_TELEMETRY_AFTER_S
    self.clock.advance(0.5)
    self.sm._guarded_tick()          # t=1002.5: 1.5 s in -> due
    self.clock.advance(0.6)
    self.sm._guarded_tick()          # t=1003.1: 0.6 s since the refresh -> not due
    self.clock.advance(0.5)
    self.sm._guarded_tick()          # t=1003.6: 1.1 s since -> due

    assert refreshes == [1000.0, 1002.5, 1003.6]

  def test_rtcm_keeps_flowing_while_a_driver_runs(self):
    """RTCM used to be forwarded on driver-idle ticks only, so a 2-3 minute
    search sequence starved the receiver past its 60 s correction timeout
    and it dropped RTK. Driver ticks forward it too, on a tighter budget."""
    budgets = []
    self.sm.gps.process_rtcm_queue = lambda time_budget_s=0.1: budgets.append(time_budget_s)
    self.sm.update_position_tracking = lambda: None
    self.sm.set_state(State.MANUAL_FORWARD)  # wheels stuck, so the driver stays active

    self.sm._guarded_tick()  # idle tick; the handler starts the driver
    self.sm._guarded_tick()  # driver ticks
    self.sm._guarded_tick()

    assert self.sm.linear_driver.active
    assert budgets == [0.1, DRIVER_RTCM_BUDGET_S, DRIVER_RTCM_BUDGET_S]

  def test_idle_tick_resets_driver_telemetry_pacing(self):
    self.sm._driver_active_since = 5.0
    self.sm._last_driver_telemetry_ts = 6.0
    self.sm._guarded_tick()  # STOPPED, no driver active
    assert self.sm._driver_active_since is None
    assert self.sm._last_driver_telemetry_ts is None

  # --- a reconnecting browser must not restart the scan -----------------

  def start_scan_at_waypoint(self, index):
    self.sm.set_path_polygon({"polygon_points": SQUARE})
    self.sm.set_state(State.SCANNING)
    self.sm.pathfinding_controller._current_waypoint_idx = index
    return self.sm.pathfinding_controller

  def test_client_sync_does_not_reset_the_path(self):
    """Before this, every websocket (re)connect re-ran the file restore,
    which rebuilt the controller and reset the waypoint index: a phone
    screen lock mid-scan sent the robot back to waypoint 0."""
    controller = self.start_scan_at_waypoint(5)
    self.sm.sync_client_callback()
    assert self.sm.pathfinding_controller is controller
    assert controller.current_waypoint_index == 5

  def test_client_sync_sends_config_polygon_and_path(self):
    self.start_scan_at_waypoint(5)
    sent = {}
    sids = []
    self.sm.web_server.send_parameters = lambda d, sid=None: (sent.update(d), sids.append(sid))
    paths = []
    self.sm.web_server.show_robot_path = lambda p, sid=None: (paths.append(p), sids.append(sid))
    self.sm.web_server.show_enu_origin = lambda lat, lon, sid=None: sids.append(sid)

    self.sm.sync_client_callback("sid-a")

    assert sent["config_parameters"]["spacing_m"] == 0.5
    assert sent["polygon_points"] == SQUARE
    assert len(paths) == 1
    assert len(paths[0]) == self.sm.pathfinding_controller.total_waypoints
    # Addressed to the connecting client, not broadcast: the other tabs
    # already have this and must not be reset by someone else's reconnect.
    # All three sends in the resync, so none of them can quietly go back
    # to broadcasting.
    assert sids == ["sid-a", "sid-a", "sid-a"]

  def test_client_sync_replays_audio_history_to_that_client(self):
    sent = []
    self.sm.web_server.send_audio_levels = lambda d, sid=None: sent.append((d, sid))

    self.sm.sync_client_callback("sid-a")

    assert len(sent) == 1
    assert sent[0][1] == "sid-a"
    assert sent[0][0]["history"] is True

  # --- audio chart status ----------------------------------------------

  def test_audio_status_tracks_whether_a_hit_would_count(self):
    self.sm.set_state(State.STOPPED)
    status = self.sm._audio_status()
    assert status["state"] == "STOPPED"
    assert not status["armed"] and not status["cooldown"] and not status["searching"]

    self.sm.set_state(State.SCANNING)
    assert self.sm._audio_status()["armed"]

    # Inside detection_cooldown_s the detector is ignored.
    self.sm._detector_ignored_until = self.clock() + 5.0
    status = self.sm._audio_status()
    assert status["cooldown"] and not status["armed"]

    self.sm.set_state(State.WAGGLE_LEFT)
    status = self.sm._audio_status()
    assert status["searching"] and not status["cooldown"]

  def test_audio_status_reports_the_vacuum(self):
    assert self.sm._audio_status()["vacuum_on"] is False
    self.sm.vacuum.turn_on_vacuum()
    assert self.sm._audio_status()["vacuum_on"] is True

  def test_regenerating_the_path_broadcasts_it(self):
    """update_path() is the call site that makes _send_path_to_client's
    broadcast default true. Send the regenerated path to one client and
    the original bug is back for the map overlay: reshape the path and
    only one tab redraws it."""
    self.start_scan_at_waypoint(5)
    sids = []
    self.sm.web_server.show_robot_path = lambda p, sid=None: sids.append(sid)

    self.sm.update_path()

    assert sids == [None]

  def test_apply_unrelated_parameter_keeps_the_path(self):
    """Every Apply used to rebuild the controller and regenerate the path."""
    controller = self.start_scan_at_waypoint(5)
    self.sm.set_unified_parameters_callback({"desired_velocity": "0.35"})
    assert self.sm.config_parameters["desired_velocity"] == 0.35
    assert self.sm.pathfinding_controller is controller
    assert controller.current_waypoint_index == 5

  def test_apply_controller_parameter_updates_in_place(self):
    controller = self.start_scan_at_waypoint(5)
    self.sm.set_unified_parameters_callback({"waypoint_reach_distance": "0.4"})
    assert self.sm.pathfinding_controller is controller
    assert controller.params.waypoint_reach_distance == 0.4
    assert controller.current_waypoint_index == 5

  def test_apply_path_shape_parameter_regenerates(self):
    controller = self.start_scan_at_waypoint(5)
    self.sm.set_unified_parameters_callback({"spacing_m": "0.7"})
    assert self.sm.pathfinding_controller is controller
    assert controller.current_waypoint_index == 0

  def test_apply_fans_out_the_heading_correction(self):
    """From #94, and exactly the kind of line this file's rewrite of
    set_unified_parameters_callback could have dropped: the fan-out there
    became conditional on something having changed, and #94's call had
    been added to the old unconditional block. Without it the UI's
    Heading Correction field silently does nothing until the next
    restart, when restore_parameters_callback applies it."""
    applied = []
    self.sm.sensors.set_heading_correction = lambda degrees: applied.append(degrees)
    self.sm.set_unified_parameters_callback({"heading_correction_deg": "-90"})
    assert self.sm.config_parameters["heading_correction_deg"] == -90.0
    assert applied == [-90.0]

  def test_apply_fans_out_the_magnetic_declination(self):
    applied = []
    self.sm.sensors.set_magnetic_declination = lambda degrees: applied.append(degrees)
    self.sm.set_unified_parameters_callback({"magnetic_declination_deg": "7.5"})
    assert self.sm.config_parameters["magnetic_declination_deg"] == 7.5
    assert applied == [7.5]

  def test_restore_applies_the_declination_default_to_an_old_save(self):
    """The bot's saved_parameters.json predates this key. A restore must
    still apply the code default (new keys reach the bot), not leave the
    sensors at 0."""
    saved = {"config_parameters": dict(self.sm.config_parameters)}
    del saved["config_parameters"]["magnetic_declination_deg"]
    saved["config_parameters"]["heading_correction_deg"] = -90.0
    applied = []
    self.sm.sensors.set_magnetic_declination = lambda degrees: applied.append(degrees)

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
      json.dump(saved, fh)
      self.sm.parameters_save_file = fh.name
    self.addCleanup(os.unlink, fh.name)

    self.sm.restore_parameters_callback()

    assert applied == [7.6]

  def test_apply_with_no_changes_touches_nothing(self):
    controller = self.start_scan_at_waypoint(5)
    self.sm.set_unified_parameters_callback({"spacing_m": "0.5", "desired_velocity": "0.2"})
    assert controller.current_waypoint_index == 5

  # --- operator clicks ----------------------------------------------------

  def test_ui_state_change_aborts_a_running_driver(self):
    self.sm.linear_driver.active = True
    self.sm.rotation_driver.active = True
    self.sm.set_state_callback("STOPPED")
    assert self.sm.state == State.STOPPED
    assert self.sm.linear_driver.active is False
    assert self.sm.rotation_driver.active is False

  def test_unknown_ui_state_is_ignored(self):
    self.sm.set_state_callback("BOGUS")
    assert self.sm.state == State.STOPPED

  def test_ui_waggle_captures_the_centre_heading(self):
    """The WAGGLE & CREEP button skips BACKUP, where the centre is normally
    captured; it must not waggle around a stale heading."""
    self.sm.sensors.get_imu_heading_enu = lambda: 1.0
    self.sm.waggle_center_heading = -2.0
    self.sm.set_state_callback("WAGGLE_LEFT")
    assert self.sm.waggle_center_heading == 1.0

  def test_setup_without_polygon_parks(self):
    self.sm.set_state(State.SETUP)
    self.sm._handle_setup_state()
    assert self.sm.state == State.STOPPED

  # --- detection cooldown -------------------------------------------------

  def test_detection_cooldown_ignores_the_detector_after_a_search(self):
    self.sm.config_parameters["detection_cooldown_s"] = 5.0
    self.sm.waggle_and_creep_count = 3
    self.sm.set_state(State.CREEP)
    self.sm._handle_creep_state()
    assert self.sm.state == State.SCANNING

    self.sm.audio_monitor.is_above = lambda: True
    self.sm._handle_scanning_state()
    assert self.sm.state == State.SCANNING, "detector must be ignored inside the cooldown"

    self.clock.advance(6.0)
    self.sm._handle_scanning_state()
    assert self.sm.state == State.BACKUP

  def test_cooldown_is_on_by_default(self):
    """The shipped default. 0 used to be the default, which meant a target
    the vacuum could not lift restarted the search every time the coil
    passed back over it."""
    assert self.sm.config_parameters["detection_cooldown_s"] == 5.0

  def test_zero_cooldown_re_triggers_immediately(self):
    self.sm.config_parameters["detection_cooldown_s"] = 0.0
    self.sm.waggle_and_creep_count = 3
    self.sm.set_state(State.CREEP)
    self.sm._handle_creep_state()
    self.sm.audio_monitor.is_above = lambda: True
    self.sm._handle_scanning_state()
    assert self.sm.state == State.BACKUP


class ZeroHeadingTest(unittest.TestCase):
  """The web UI's Zero Heading button: point the robot at true north (by a
  phone compass), press it, and the heading reads 0 from then on,
  restarts included."""

  def setUp(self):
    self.sensors = FakeSensors()
    self.sm = self.make_sm(self.sensors)
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.save_file = os.path.join(self.tmp.name, "saved_parameters.json")
    self.sm.parameters_save_file = self.save_file
    self.pushed = []
    self.sm.web_server.send_config_values = self.pushed.append
    self.sm._last_gnss_data = {"do_imu": True, "imu_dead": False}

  def make_sm(self, sensors):
    return StateMachine(
      sensors=sensors,
      vacuum=FakeVacuum(),
      gps=FakeGPS(),
      vesc_controller=RecordingVESC(),
      audio_monitor=FakeAudioMonitor(),
      time_fn=FakeClock(),
    )

  def raw(self, degrees):
    self.sensors.get_raw_heading_deg = lambda: degrees

  def compass_deg(self, sensors=None):
    """The compass heading the UI shows, from the ENU heading."""
    enu = math.degrees((sensors or self.sensors).get_imu_heading_enu())
    return (90.0 - enu) % 360.0

  def assert_reads_zero(self, sensors=None):
    c = self.compass_deg(sensors)
    self.assertAlmostEqual(min(c, 360.0 - c), 0.0, delta=0.006)

  def write_save(self, data):
    with open(self.save_file, "w") as f:
      json.dump(data, f)

  def read_save(self):
    with open(self.save_file) as f:
      return json.load(f)

  def test_heading_reads_zero_after_zeroing(self):
    # The bug this fixes: with a -155.1 correction and 7.7 declination,
    # zeroing used to leave the heading at 212.6, not 0. Pin the bot's 7.7
    # rather than lean on the code default, which can change.
    self.sm.set_unified_parameters_callback({"magnetic_declination_deg": "7.7"})
    self.sm.config_parameters["heading_correction_deg"] = -155.1
    self.sensors.set_heading_correction(-155.1)
    self.raw(212.6)
    with self.assertLogs("state_machine", level="INFO") as logs:
      self.sm.zero_heading_callback()
    self.assertAlmostEqual(self.sm.config_parameters["heading_correction_deg"], 139.7)
    self.assertEqual(self.sensors.heading_correction_deg,
                     self.sm.config_parameters["heading_correction_deg"])
    self.assert_reads_zero()
    self.assertTrue(any("-155.1 -> 139.7" in line for line in logs.output), logs.output)

  def test_wraps_and_uses_the_configured_declination(self):
    self.sm.set_unified_parameters_callback({"magnetic_declination_deg": "-12.3"})
    for raw in (0.0, 5.0, 179.0, 192.3, 350.0):
      self.raw(raw)
      self.sm.zero_heading_callback()
      correction = self.sm.config_parameters["heading_correction_deg"]
      self.assertTrue(-180.0 < correction <= 180.0, (raw, correction))
      self.assert_reads_zero()

  def test_persists_only_that_key(self):
    self.write_save({
      "config_parameters": {"heading_correction_deg": -90.0, "desired_velocity": 0.2,
                            "some_old_key": "kept"},
      "polygon_points": SQUARE,
      "timestamp": 1.0,
    })
    # An unsaved live tweak, which zeroing must not save as a side effect.
    self.sm.config_parameters["desired_velocity"] = 0.9
    self.raw(100.0)
    self.sm.zero_heading_callback()
    saved = self.read_save()
    self.assertEqual(saved["config_parameters"], {
      "heading_correction_deg": -107.6, "desired_velocity": 0.2, "some_old_key": "kept",
    })
    self.assertEqual(saved["polygon_points"], SQUARE)
    self.assertFalse(os.path.exists(self.save_file + ".tmp"))

  def test_starts_a_save_file_when_there_is_none(self):
    self.raw(100.0)
    self.sm.zero_heading_callback()
    self.assertEqual(self.read_save()["config_parameters"], {"heading_correction_deg": -107.6})

  def test_survives_a_restart(self):
    self.raw(100.0)
    self.sm.zero_heading_callback()
    sensors = FakeSensors()
    sensors.get_raw_heading_deg = lambda: 100.0
    restarted = self.make_sm(sensors)
    restarted.parameters_save_file = self.save_file
    restarted.restore_parameters_callback()
    self.assertEqual(restarted.config_parameters["heading_correction_deg"], -107.6)
    self.assert_reads_zero(sensors)

  def test_pushes_the_new_value_to_the_ui(self):
    self.raw(100.0)
    self.sm.zero_heading_callback()
    self.assertEqual(self.pushed, [{"heading_correction_deg": -107.6}])

  def test_unreadable_save_file_is_left_alone(self):
    with open(self.save_file, "w") as f:
      f.write("{not json")
    self.raw(100.0)
    with self.assertLogs("state_machine", level="ERROR"):
      self.sm.zero_heading_callback()
    with open(self.save_file) as f:
      self.assertEqual(f.read(), "{not json")
    # The live value still applies; only the save failed.
    self.assert_reads_zero()

  def assert_no_op(self):
    self.assertEqual(self.sm.config_parameters["heading_correction_deg"], -90.0)
    self.assertEqual(self.sensors.heading_correction_deg, -90.0)
    self.assertFalse(os.path.exists(self.save_file))
    self.assertEqual(self.pushed, [])

  def test_dead_imu_is_a_no_op(self):
    self.sm.set_unified_parameters_callback({"heading_correction_deg": "-90"})
    for gnss in ({"do_imu": True, "imu_dead": True}, {"do_imu": False, "imu_dead": False}):
      self.sm._last_gnss_data = gnss
      self.sensors.get_raw_heading_deg = mock.Mock(return_value=100.0)
      with self.assertLogs("state_machine", level="WARNING") as logs:
        self.sm.zero_heading_callback()
      self.assertIn("IMU is reported dead", logs.output[0])
      # A dead IMU's heading is stale: it must not even be read.
      self.sensors.get_raw_heading_deg.assert_not_called()
      self.assert_no_op()

  def test_failed_imu_read_is_a_no_op(self):
    self.sm.set_unified_parameters_callback({"heading_correction_deg": "-90"})
    for error in (TimeoutError("Bridge timeout"), ValueError("not finite")):
      self.sensors.get_raw_heading_deg = mock.Mock(side_effect=error)
      with self.assertLogs("state_machine", level="WARNING") as logs:
        self.sm.zero_heading_callback()
      self.assertIn("could not read the IMU heading", logs.output[0])
      self.assert_no_op()

  def test_warns_when_the_magnetometer_is_not_calibrated(self):
    self.raw(100.0)
    self.sensors.get_mag_calibration_status = lambda: 1
    with self.assertLogs("state_machine", level="WARNING") as logs:
      self.sm.zero_heading_callback()
    self.assertIn("calibration status is 1 of 3", logs.output[0])
    # A warning, not a refusal.
    self.assertEqual(self.sm.config_parameters["heading_correction_deg"], -107.6)

  def test_calibrated_magnetometer_does_not_warn(self):
    self.raw(100.0)
    with self.assertNoLogs("state_machine", level="WARNING"):
      self.sm.zero_heading_callback()

  def test_code_defaults_reach_the_sensors_without_a_save_file(self):
    """The real Sensors starts at declination 0. With no save file,
    restore_parameters_callback returns before its fan-out, so only
    __init__ can hand the sensors the 7.6 default."""
    class Recording(FakeSensors):
      def __init__(self):
        super().__init__()
        self.magnetic_declination_deg = 0.0
        self.heading_correction_deg = None

    cwd = os.getcwd()
    os.chdir(self.tmp.name)  # no saved_parameters.json here
    self.addCleanup(os.chdir, cwd)
    sensors = Recording()
    self.make_sm(sensors)
    self.assertEqual(sensors.magnetic_declination_deg, 7.6)
    self.assertEqual(sensors.heading_correction_deg, 0.0)

  def test_web_handler_reaches_it(self):
    self.raw(100.0)
    self.sm.web_server.on_zero_heading("sid1", {})
    self.assertEqual(self.sm.config_parameters["heading_correction_deg"], -107.6)


# What the individual Bridge reads report, and - deliberately different - what
# the sketch folds into get_gnss_info. No real bot disagrees with itself like
# this; the split is what lets these tests say which source a value came from,
# rather than only counting calls.
FALLBACK_LAT = 39.7010
FALLBACK_LON = -105.2042
FALLBACK_ALT = 1600.0
FALLBACK_HEADING_RAD = 2.0
FALLBACK_MAG_CAL = 1

TELEMETRY_LAT = 39.7011
TELEMETRY_LON = -105.2040
TELEMETRY_ALT = 1723.5
TELEMETRY_MAG_CAL = 3


class CountingGPS(FakeGPS):
  """FakeGPS pinned to one spot that counts the per-field reads.

  Pinned because the base class walks a slow circle in real time, which would
  make the expected payload values depend on the wall clock. get_gps_coordinates
  and get_altitude answer with the FALLBACK_* values while get_gnss_info reports
  the TELEMETRY_* ones, so a payload value identifies its own source.
  """

  def __init__(self, telemetry_in_gnss_info):
    super().__init__(center_lat=TELEMETRY_LAT, center_lon=TELEMETRY_LON,
                     altitude=TELEMETRY_ALT,
                     telemetry_in_gnss_info=telemetry_in_gnss_info)
    # Merged into get_gnss_info()'s JSON last, so a test can hand-build a
    # half-upgraded payload that carries only some of the new keys.
    self.extra = {}
    self.coordinate_calls = 0
    self.altitude_calls = 0

  def _latlon(self):
    return TELEMETRY_LAT, TELEMETRY_LON

  def get_gps_coordinates(self):
    self.coordinate_calls += 1
    return FALLBACK_LAT, FALLBACK_LON

  def get_altitude(self):
    self.altitude_calls += 1
    return FALLBACK_ALT

  def get_gnss_info(self):
    info = json.loads(super().get_gnss_info())
    info.update(self.extra)
    return json.dumps(info)


class CountingSensors(FakeSensors):
  """FakeSensors that counts the two reads the sketch's telemetry replaces."""

  def __init__(self):
    super().__init__()
    self.heading_calls = 0
    self.mag_calls = 0

  def get_imu_heading_enu(self):
    self.heading_calls += 1
    return FALLBACK_HEADING_RAD

  def get_mag_calibration_status(self):
    self.mag_calls += 1
    return FALLBACK_MAG_CAL


class SingleCallTelemetryTest(unittest.TestCase):
  """update_position_tracking() reads position, heading and mag status out of
  get_gnss_info when the flashed sketch puts them there, and falls back to the
  individual Bridge calls when it does not.

  The fallback is what makes this deployable ahead of the sketch, so it is
  pinned just as hard as the fast path.
  """

  def build(self, telemetry_in_gnss_info):
    self.gps = CountingGPS(telemetry_in_gnss_info=telemetry_in_gnss_info)
    self.sensors = CountingSensors()
    sm = StateMachine(
      sensors=self.sensors,
      vacuum=FakeVacuum(),
      gps=self.gps,
      vesc_controller=RecordingVESC(),
      audio_monitor=FakeAudioMonitor(),
      time_fn=FakeClock(),
    )
    # StateMachine.__init__ reads get_altitude() once for reference_altitude.
    # Zero the counters afterwards so they only describe the tick under test.
    self.gps.coordinate_calls = 0
    self.gps.altitude_calls = 0
    self.sensors.heading_calls = 0
    self.sensors.mag_calls = 0
    self.sent = {}
    sm.web_server.show_robot_position = lambda d: self.sent.update(d)
    return sm

  # --- the sketch supplies everything -----------------------------------

  def test_sketch_telemetry_skips_the_per_field_reads(self):
    """Six Bridge round-trips a tick collapse to one. That one read is the
    point: separate get_latitude / get_longitude / get_altitude calls can
    straddle a new PVT and mix two fixes into one position."""
    sm = self.build(telemetry_in_gnss_info=True)
    sm.update_position_tracking()
    assert self.sent, "update_position_tracking sent no payload at all"
    self.assertEqual(self.gps.coordinate_calls, 0)
    self.assertEqual(self.gps.altitude_calls, 0)
    self.assertEqual(self.sensors.heading_calls, 0)
    self.assertEqual(self.sensors.mag_calls, 0)

  def test_sketch_telemetry_fills_the_web_payload(self):
    sm = self.build(telemetry_in_gnss_info=True)
    sm.update_position_tracking()
    self.assertEqual(self.sent["loc_lat"], TELEMETRY_LAT)
    self.assertEqual(self.sent["loc_long"], TELEMETRY_LON)
    # The JSON's "heading" is raw compass degrees, so it has to go through the
    # same ENU conversion get_imu_heading_enu applies: 90 deg east -> 0 rad.
    self.assertAlmostEqual(self.sent["heading"], 0.0, places=12)
    self.assertEqual(self.sent["mag_calibration_status"], TELEMETRY_MAG_CAL)

  def test_sketch_telemetry_fills_the_pose_snapshot(self):
    """Navigation steers off _pose_snapshot, so it must come from the same
    JSON snapshot the payload did - not half from one source, half the other."""
    sm = self.build(telemetry_in_gnss_info=True)
    sm.update_position_tracking()
    gps_lat, gps_long, heading, x, y = sm._pose_snapshot
    self.assertEqual(gps_lat, TELEMETRY_LAT)
    self.assertEqual(gps_long, TELEMETRY_LON)
    self.assertAlmostEqual(heading, 0.0, places=12)
    # The ENU origin is this same spot, so the robot sits on it.
    self.assertAlmostEqual(x, 0.0, places=6)
    self.assertAlmostEqual(y, 0.0, places=6)

  def test_sketch_telemetry_uses_its_own_altitude(self):
    """enu_z is measured against the origin's altitude, which is the same
    number here - proof the JSON's "alt" was used, not FALLBACK_ALT."""
    sm = self.build(telemetry_in_gnss_info=True)
    sm.update_position_tracking()
    self.assertAlmostEqual(self.sent["enu_z"], 0.0, places=6)

  def test_heading_monitor_sees_the_snapshot_pose(self):
    """The heading-bias monitor must judge the same pose navigation steers
    on, i.e. the one from the JSON snapshot, with the same gnss_data."""
    sm = self.build(telemetry_in_gnss_info=True)
    seen = []
    sm._update_heading_monitor = lambda x, y, heading, gnss: seen.append((x, y, heading, gnss))
    sm.update_position_tracking()
    self.assertEqual(len(seen), 1)
    x, y, heading, gnss = seen[0]
    _lat, _lon, snap_heading, snap_x, snap_y = sm._pose_snapshot
    self.assertEqual((x, y, heading), (snap_x, snap_y, snap_heading))
    self.assertAlmostEqual(heading, 0.0, places=12)
    self.assertEqual(gnss["lat"], TELEMETRY_LAT)

  # --- an older flashed sketch supplies none of it ----------------------

  def test_an_old_sketch_still_makes_the_individual_calls(self):
    sm = self.build(telemetry_in_gnss_info=False)
    sm.update_position_tracking()
    self.assertEqual(self.gps.coordinate_calls, 1)
    self.assertEqual(self.gps.altitude_calls, 1)
    self.assertEqual(self.sensors.heading_calls, 1)
    self.assertEqual(self.sensors.mag_calls, 1)

  def test_an_old_sketch_fills_the_payload_from_those_calls(self):
    sm = self.build(telemetry_in_gnss_info=False)
    sm.update_position_tracking()
    self.assertEqual(self.sent["loc_lat"], FALLBACK_LAT)
    self.assertEqual(self.sent["loc_long"], FALLBACK_LON)
    self.assertAlmostEqual(
      self.sent["heading"], math.degrees(FALLBACK_HEADING_RAD), places=12)
    self.assertEqual(self.sent["mag_calibration_status"], FALLBACK_MAG_CAL)

  def test_an_old_sketch_fills_the_pose_snapshot_from_those_calls(self):
    sm = self.build(telemetry_in_gnss_info=False)
    sm.update_position_tracking()
    gps_lat, gps_long, heading, _x, _y = sm._pose_snapshot
    self.assertEqual(gps_lat, FALLBACK_LAT)
    self.assertEqual(gps_long, FALLBACK_LON)
    self.assertEqual(heading, FALLBACK_HEADING_RAD)

  # --- a half-upgraded payload ------------------------------------------

  def test_mag_cal_alone_does_not_switch_the_pose_over(self):
    """The mag key is independent of the pose keys, so each saves its own
    round-trip without the other."""
    sm = self.build(telemetry_in_gnss_info=False)
    self.gps.extra = {"mag_cal": TELEMETRY_MAG_CAL}
    sm.update_position_tracking()
    self.assertEqual(self.sent["mag_calibration_status"], TELEMETRY_MAG_CAL)
    self.assertEqual(self.sensors.mag_calls, 0)
    self.assertEqual(self.sent["loc_lat"], FALLBACK_LAT)
    self.assertEqual(self.gps.coordinate_calls, 1)
    self.assertEqual(self.sensors.heading_calls, 1)

  def test_a_pose_missing_its_heading_falls_all_the_way_back(self):
    """All four pose keys or none. Taking lat/lon from the JSON and the
    heading from a separate Bridge read would mix two instants into one pose."""
    sm = self.build(telemetry_in_gnss_info=False)
    self.gps.extra = {"lat": TELEMETRY_LAT, "lon": TELEMETRY_LON, "alt": TELEMETRY_ALT}
    sm.update_position_tracking()
    self.assertEqual(self.gps.coordinate_calls, 1)
    self.assertEqual(self.gps.altitude_calls, 1)
    self.assertEqual(self.sensors.heading_calls, 1)
    self.assertEqual(self.sent["loc_lat"], FALLBACK_LAT)

  def test_a_null_pose_key_falls_all_the_way_back(self):
    """A sketch that reports the key but has nothing to put in it yet."""
    sm = self.build(telemetry_in_gnss_info=True)
    self.gps.extra = {"heading": None}
    sm.update_position_tracking()
    self.assertEqual(self.gps.coordinate_calls, 1)
    self.assertEqual(self.sent["loc_lat"], FALLBACK_LAT)


if __name__ == "__main__":
  unittest.main()
