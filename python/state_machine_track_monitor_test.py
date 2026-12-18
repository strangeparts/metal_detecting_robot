"""StateMachine wiring for the heading-bias / cross-track monitor.

The estimator itself is covered in track_monitor_test.py. These pin the
thin hooks: what the state machine feeds it, that its output reaches the
web payload, and that a monitor failure cannot cost a tick its pose.
Same harness as state_machine_test.py (python/dev on sys.path for the
fakes and the `arduino` stub); injected clock, no sleeps.
"""

import math
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "dev"), HERE):
  if path not in sys.path:
    sys.path.insert(0, path)

from fakes import FakeAudioMonitor, FakeGPS, FakeSensors, FakeVacuum
from state_machine import State, StateMachine
from state_machine_test import FakeClock, RecordingVESC


class ScriptedSensors(FakeSensors):
  """IMU whose ENU heading the test sets directly."""

  def __init__(self):
    super().__init__()
    self.heading_enu = 0.0

  def get_imu_heading_enu(self):
    return self.heading_enu


class ScriptedGPS(FakeGPS):
  """GPS whose ENU position the test sets directly."""

  def __init__(self):
    super().__init__()
    self.x = 0.0
    self.y = 0.0

  def get_gps_coordinates(self):
    lat, lon, _ = self.xy_to_gps(self.x, self.y, self._altitude)
    return lat, lon


class TrackMonitorWiringTest(unittest.TestCase):

  def setUp(self):
    self.clock = FakeClock()
    self.sensors = ScriptedSensors()
    self.gps = ScriptedGPS()
    self.sm = StateMachine(
      sensors=self.sensors,
      vacuum=FakeVacuum(),
      gps=self.gps,
      vesc_controller=RecordingVESC(),
      audio_monitor=FakeAudioMonitor(),
      time_fn=self.clock,
    )
    fd, save_file = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    os.unlink(save_file)
    self.addCleanup(lambda: os.path.exists(save_file) and os.unlink(save_file))
    self.sm.parameters_save_file = save_file
    self.sent = {}
    self.sm.web_server.show_robot_position = lambda d: self.sent.update(d)

  def drive_east(self, metres, bias_deg, speed=0.2):
    """Move the robot due east, IMU reading bias_deg clockwise of east."""
    # Compass 90 + bias -> ENU 0 - bias.
    self.sensors.heading_enu = math.radians(-bias_deg)
    steps = int(round(metres / (speed * 0.2)))
    for _ in range(steps + 1):
      self.sm.update_position_tracking()
      self.clock.advance(0.2)
      self.gps.x += speed * 0.2

  def test_monitor_fields_reach_the_web_payload(self):
    """Pin the splat into the position payload, like the failsafe test does."""
    self.sm.update_position_tracking()
    for key in ("hb_valid", "hb_status", "hb_window_n", "hb_total_n",
                "xt_valid", "xt_status", "xt_n", "xt_window_s"):
      assert key in self.sent, "%s never reached the web payload" % key

  def test_scanning_drive_measures_the_bias(self):
    self.sm.set_state(State.SCANNING)
    self.sm.config_parameters["heading_correction_deg"] = -155.1
    self.drive_east(3.0, bias_deg=6.0)
    assert self.sent["hb_valid"] is True
    assert self.sent["hb_status"] == "ok"
    assert self.sent["hb_total_n"] >= 4
    self.assertAlmostEqual(self.sent["hb_bias_deg"], 6.0, places=3)
    self.assertAlmostEqual(self.sent["hb_last_course_deg"], 90.0, places=3)
    self.assertAlmostEqual(self.sent["hb_implied_correction_deg"], -161.1, places=3)

  def test_stopped_robot_is_not_sampled(self):
    self.sm.set_state(State.STOPPED)
    self.drive_east(3.0, bias_deg=6.0)
    assert self.sent["hb_status"] == "not driving straight"
    assert self.sent["hb_total_n"] == 0
    assert self.sent.get("hb_bias_deg") is None

  def test_shop_without_rtk_is_invalid_and_harmless(self):
    self.gps.get_gnss_info = lambda: '{"fix_t": 3, "acc": 1.4, "carr": 0}'
    self.sm.set_state(State.SCANNING)
    self.drive_east(3.0, bias_deg=6.0)
    assert self.sent["hb_status"] == "no RTK"
    assert self.sent["hb_valid"] is False
    assert self.sm._pose_snapshot is not None

  def test_straight_drive_direction(self):
    sm = self.sm
    sm.set_state(State.STOPPED)
    assert sm._straight_drive_direction() == (None, None)
    sm.set_state(State.SCANNING)
    assert sm._straight_drive_direction() == (1, "scan")
    sm.linear_driver.start(-1.0)  # BACKUP / manual backward
    assert sm._straight_drive_direction() == (-1, "drive")
    sm.linear_driver.active = False
    sm.linear_driver.start(0.1)  # CREEP / manual forward
    assert sm._straight_drive_direction() == (1, "drive")
    sm.linear_driver.active = False
    sm.rotation_driver.start_relative(0.3)  # waggle / manual turn
    assert sm._straight_drive_direction() == (None, None)

  def test_monitor_failure_keeps_the_pose(self):
    def boom(*args, **kwargs):
      raise RuntimeError("monitor bug")
    self.sm.track_monitor.heading.update = boom
    self.sm.track_monitor.status = boom
    with self.assertLogs("state_machine", level="ERROR"):
      self.sm.update_position_tracking()
    assert self.sm._pose_snapshot is not None
    assert "loc_lat" in self.sent

  def test_heading_correction_change_resets_the_estimate(self):
    self.sm.set_state(State.SCANNING)
    self.drive_east(3.0, bias_deg=6.0)
    assert self.sm.track_monitor.heading.total_samples > 0
    self.sm.set_unified_parameters_callback({"heading_correction_deg": "-150"})
    self.sm.update_position_tracking()
    assert self.sm.track_monitor.heading.total_samples == 0

  def test_declination_change_resets_the_estimate(self):
    self.sm.set_state(State.SCANNING)
    self.drive_east(3.0, bias_deg=6.0)
    assert self.sm.track_monitor.heading.total_samples > 0
    self.sm.set_unified_parameters_callback({"magnetic_declination_deg": "8.0"})
    self.sm.update_position_tracking()
    assert self.sm.track_monitor.heading.total_samples == 0

  def test_zero_heading_resets_the_estimate(self):
    # Zero Heading rewrites heading_correction_deg, which moves the heading
    # reference the samples were measured in.
    self.sm.set_state(State.SCANNING)
    self.drive_east(3.0, bias_deg=6.0)
    assert self.sm.track_monitor.heading.total_samples > 0
    before = self.sm.config_parameters["heading_correction_deg"]
    self.sm.zero_heading_callback()
    assert self.sm.config_parameters["heading_correction_deg"] != before
    self.sm.update_position_tracking()
    assert self.sm.track_monitor.heading.total_samples == 0

  def test_summary_line_fires_from_the_hook(self):
    self.sm.set_state(State.SCANNING)
    with self.assertLogs("track_monitor", level="INFO") as logs:
      self.drive_east(5.0, bias_deg=6.0)  # 25 s of ticks
    assert any("Track monitor: heading bias +6.0 deg" in r.getMessage() for r in logs.records)

  def test_navigation_feeds_the_cross_track_monitor(self):
    # An eastbound lane along y=0 with 1 m waypoints.
    self.sm.path = [(float(i), 0.0) for i in range(6)]
    self.sm.pathfinding_controller.set_path(np.array(self.sm.path))
    self.sm.pathfinding_controller._current_waypoint_idx = 3
    self.sm.set_state(State.SCANNING)
    # 4 cm right of the lane, between waypoints 2 and 3.
    self.sm._pose_snapshot = (0.0, 0.0, 0.0, 2.5, -0.04)
    self.sm._last_gnss_data = {}
    output = self.sm._run_navigation_calculations("scanning")
    assert output["status"] == "ok"
    xt = self.sm.track_monitor.cross_track
    self.assertAlmostEqual(xt.current_m, -0.04)
    assert xt.status == "ok"
    rms, max_abs, n = xt.stats()
    assert n == 1

  def test_cross_track_only_sampled_while_scanning(self):
    """The controller stays active after STOPPED and through a search, so
    navigation keeps running; a parked robot must not feed the lane stats."""
    self.sm.path = [(float(i), 0.0) for i in range(6)]
    self.sm.pathfinding_controller.set_path(np.array(self.sm.path))
    self.sm.pathfinding_controller._current_waypoint_idx = 3
    self.sm._pose_snapshot = (0.0, 0.0, 0.0, 2.5, -0.04)
    self.sm._last_gnss_data = {}
    for state in (State.STOPPED, State.WAGGLE_LEFT):
      self.sm.set_state(state)
      assert self.sm._run_navigation_calculations(state.name)["status"] == "ok"
    assert self.sm.track_monitor.cross_track.stats() == (None, None, 0)


if __name__ == "__main__":
  unittest.main()
