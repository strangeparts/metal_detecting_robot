"""Tests for track_monitor: heading-bias estimation and cross-track error.

Every test drives the monitors with synthetic poses and an injected clock;
nothing sleeps.
"""

import logging
import math
import unittest

import track_monitor
from track_monitor import (
  CrossTrackMonitor,
  HeadingBiasEstimator,
  TrackMonitor,
  circular_median_deg,
  signed_cross_track,
  wrap_deg,
)

GOOD_FIX = {"carr": 2, "acc": 0.014}
TICK_S = 0.2  # the state machine's driver-idle tick


class FakeClock:

  def __init__(self):
    self.t = 1000.0

  def __call__(self):
    return self.t

  def advance(self, seconds):
    self.t += seconds


def compass_to_enu_rad(compass_deg):
  return math.radians(90.0 - compass_deg)


def drive(est, clock, course_compass_deg, bias_deg, *, speed=0.2, seconds=10.0,
          direction=1, start=(0.0, 0.0), gnss=GOOD_FIX, mode="scan",
          frame_key=None, heading_correction_deg=None, yaw_rate_dps=0.0):
  """Drive a straight (or constant-rate arc) line and feed every tick to est.

  The robot really travels along course_compass_deg (reversed when
  direction is -1, so it POINTS the other way), and its IMU reads its true
  pointing direction plus bias_deg, clockwise-positive. Returns the end
  position and the samples the estimator produced.
  """
  x, y = start
  travel = course_compass_deg
  samples = []
  steps = int(round(seconds / TICK_S))
  for _ in range(steps + 1):
    pointing = travel + 180.0 if direction == -1 else travel
    imu = compass_to_enu_rad(pointing + bias_deg)
    err = est.update(x, y, imu, gnss, direction, mode=mode, frame_key=frame_key,
                     heading_correction_deg=heading_correction_deg)
    if err is not None:
      samples.append(err)
    clock.advance(TICK_S)
    # Advance along the travel direction at mid-step heading.
    mid = travel + 0.5 * yaw_rate_dps * TICK_S
    x += speed * TICK_S * math.sin(math.radians(mid))
    y += speed * TICK_S * math.cos(math.radians(mid))
    travel += yaw_rate_dps * TICK_S
  return (x, y), samples


class WrapTest(unittest.TestCase):

  def test_wrap_deg(self):
    self.assertAlmostEqual(wrap_deg(190.0), -170.0)
    self.assertAlmostEqual(wrap_deg(-190.0), 170.0)
    self.assertAlmostEqual(wrap_deg(180.0), 180.0)
    self.assertAlmostEqual(wrap_deg(-180.0), 180.0)
    self.assertAlmostEqual(wrap_deg(725.0), 5.0)

  def test_circular_median_across_the_seam(self):
    # Plain median of these is ~0; the real answer is ~180.
    self.assertAlmostEqual(abs(circular_median_deg([179.0, -179.0, 178.0, -178.0, 180.0])),
                           180.0, places=6)
    self.assertAlmostEqual(circular_median_deg([-2.0, -1.0, 3.0]), -1.0, places=6)


class HeadingBiasEstimatorTest(unittest.TestCase):

  def setUp(self):
    self.clock = FakeClock()
    self.est = HeadingBiasEstimator(time_fn=self.clock)

  def test_known_bias_on_a_straight_drive(self):
    _, samples = drive(self.est, self.clock, course_compass_deg=30.0, bias_deg=7.0)
    # 2 m at 0.2 m/s in 0.5 m windows.
    self.assertGreaterEqual(len(samples), 3)
    for s in samples:
      self.assertAlmostEqual(s, 7.0, places=6)
    self.assertAlmostEqual(self.est.bias_deg, 7.0, places=6)
    self.assertAlmostEqual(self.est.last_course_deg, 30.0, places=6)
    self.assertEqual(self.est.status, "ok")
    self.assertEqual(self.est.total_samples, len(samples))

  def test_negative_bias_sign(self):
    drive(self.est, self.clock, course_compass_deg=200.0, bias_deg=-12.5)
    self.assertAlmostEqual(self.est.bias_deg, -12.5, places=6)

  def test_bias_from_status_fields_and_implied_correction(self):
    drive(self.est, self.clock, course_compass_deg=90.0, bias_deg=4.0,
          heading_correction_deg=-155.1)
    fields = self.est.status_fields()
    self.assertTrue(fields["hb_valid"])
    self.assertAlmostEqual(fields["hb_bias_deg"], 4.0, places=6)
    self.assertAlmostEqual(fields["hb_implied_correction_deg"], -159.1, places=6)
    self.assertEqual(fields["hb_window_n"], fields["hb_total_n"])

  def test_wraparound_near_north(self):
    # Travelling at 358 deg with the IMU reading 3 deg (bias +5): the raw
    # difference is -355, which must wrap to +5.
    drive(self.est, self.clock, course_compass_deg=358.0, bias_deg=5.0)
    self.assertAlmostEqual(self.est.bias_deg, 5.0, places=6)
    self.assertAlmostEqual(self.est.last_course_deg, 358.0, places=6)

  def test_wraparound_near_south_in_enu(self):
    # Compass 270 (west) is ENU +-180, the seam of atan2.
    drive(self.est, self.clock, course_compass_deg=270.0, bias_deg=-3.0)
    self.assertAlmostEqual(self.est.bias_deg, -3.0, places=6)

  def test_bias_near_180_is_not_averaged_to_zero(self):
    # A correction that is off by ~180 (the -155.1 being backwards, say).
    drive(self.est, self.clock, course_compass_deg=45.0, bias_deg=178.0, seconds=5.0)
    drive(self.est, self.clock, course_compass_deg=45.0, bias_deg=-178.0, seconds=5.0,
          start=(10.0, 10.0))
    self.assertGreater(abs(self.est.bias_deg), 175.0)

  def test_reverse_drive_is_flipped(self):
    _, samples = drive(self.est, self.clock, course_compass_deg=120.0, bias_deg=6.0,
                       direction=-1, mode="drive")
    self.assertTrue(samples)
    self.assertAlmostEqual(self.est.bias_deg, 6.0, places=6)
    # The course reported is the way the robot points, not the way it moves.
    self.assertAlmostEqual(self.est.last_course_deg, 300.0, places=6)

  def test_turning_is_rejected(self):
    _, samples = drive(self.est, self.clock, course_compass_deg=0.0, bias_deg=0.0,
                       yaw_rate_dps=20.0)
    self.assertEqual(samples, [])
    self.assertEqual(self.est.status, "turning")

  def test_yaw_rate_gate_alone(self):
    # A single 3 deg heading step in one 0.2 s tick: 15 deg/s, over the rate
    # gate, but far inside the 10 deg window-spread gate.
    for i in range(5):
      self.est.update(0.0, 0.04 * i, 0.0, GOOD_FIX, 1, mode="scan")
      self.clock.advance(TICK_S)
    self.est.update(0.0, 0.2, math.radians(3.0), GOOD_FIX, 1, mode="scan")
    self.assertEqual(self.est.status, "turning")
    self.assertEqual(len(self.est._window), 1)

  def test_window_spread_gate_alone(self):
    # 6 deg/s never trips the 8 deg/s rate gate, but at 0.1 m/s the 0.5 m
    # window takes 5 s, i.e. 30 deg of turn - past the 10 deg spread gate.
    _, samples = drive(self.est, self.clock, course_compass_deg=0.0, bias_deg=0.0,
                       speed=0.1, seconds=20.0, yaw_rate_dps=6.0)
    self.assertEqual(samples, [])
    self.assertEqual(self.est.status, "turning")

  def test_gentle_arc_measures_the_bias(self):
    # The waypoint controller pursues a point ahead, so a biased robot arcs
    # gently. Chord vs mean heading is exact for a constant-rate arc.
    _, samples = drive(self.est, self.clock, course_compass_deg=10.0, bias_deg=-8.0,
                       yaw_rate_dps=3.0)
    self.assertTrue(samples)
    self.assertAlmostEqual(self.est.bias_deg, -8.0, delta=0.2)

  def test_slow_is_rejected(self):
    _, samples = drive(self.est, self.clock, course_compass_deg=0.0, bias_deg=2.0,
                       speed=0.03, seconds=30.0)
    self.assertEqual(samples, [])
    self.assertEqual(self.est.status, "slow")

  def test_stationary_is_rejected(self):
    _, samples = drive(self.est, self.clock, course_compass_deg=0.0, bias_deg=2.0,
                       speed=0.0, seconds=20.0)
    self.assertEqual(samples, [])
    self.assertEqual(self.est.status, "slow")

  def test_no_rtk_is_invalid(self):
    _, samples = drive(self.est, self.clock, course_compass_deg=0.0, bias_deg=2.0,
                       gnss={"carr": 0, "acc": 1.2})
    self.assertEqual(samples, [])
    self.assertEqual(self.est.status, "no RTK")
    self.assertFalse(self.est.status_fields()["hb_valid"])
    self.assertIsNone(self.est.status_fields()["hb_bias_deg"])

  def test_rtk_float_and_missing_carrier_are_invalid(self):
    drive(self.est, self.clock, 0.0, 2.0, gnss={"carr": 1, "acc": 0.2})
    self.assertEqual(self.est.status, "RTK float")
    drive(self.est, self.clock, 0.0, 2.0, gnss={"acc": 0.01})
    self.assertEqual(self.est.status, "no RTK")
    drive(self.est, self.clock, 0.0, 2.0, gnss={})
    self.assertEqual(self.est.status, "no RTK")
    self.assertEqual(self.est.total_samples, 0)

  def test_poor_accuracy_is_invalid(self):
    _, samples = drive(self.est, self.clock, 0.0, 2.0, gnss={"carr": 2, "acc": 0.12})
    self.assertEqual(samples, [])
    self.assertEqual(self.est.status, "accuracy 12 cm")

  def test_not_driving_straight(self):
    _, samples = drive(self.est, self.clock, 0.0, 2.0, direction=None)
    self.assertEqual(samples, [])
    self.assertEqual(self.est.status, "not driving straight")

  def test_mode_change_starts_a_new_window(self):
    # 0.4 m forward while scanning, then 0.4 m further forward under a
    # linear driver. Joined, the window would cover 0.8 m and produce a
    # sample; split at the mode change, neither leg reaches 0.5 m.
    end, samples = drive(self.est, self.clock, 0.0, 0.0, seconds=1.8)
    self.assertEqual(samples, [])
    _, samples = drive(self.est, self.clock, 0.0, 0.0, seconds=1.8, mode="drive", start=end)
    self.assertEqual(samples, [])

  def test_same_mode_joins_the_window(self):
    # Control for the test above: the same two legs in one mode do sample.
    end, _ = drive(self.est, self.clock, 0.0, 0.0, seconds=1.8)
    _, samples = drive(self.est, self.clock, 0.0, 0.0, seconds=1.8, start=end)
    self.assertTrue(samples)

  def test_frame_change_resets_the_estimate(self):
    drive(self.est, self.clock, 0.0, 5.0, frame_key=(-155.1, 7.7, 0.0))
    self.assertGreater(self.est.total_samples, 0)
    self.est.update(0.0, 0.0, 0.0, GOOD_FIX, 1, mode="scan", frame_key=(-150.0, 7.7, 0.0))
    self.assertEqual(self.est.total_samples, 0)
    self.assertIsNone(self.est.bias_deg)

  def test_sample_gap_restarts_the_window(self):
    self.est.update(0.0, 0.0, 0.0, GOOD_FIX, 1, mode="scan")
    self.clock.advance(5.0)
    # 1 m east after a 5 s silence: not joined across the gap.
    self.assertIsNone(self.est.update(1.0, 0.0, 0.0, GOOD_FIX, 1, mode="scan"))
    self.assertEqual(self.est.total_samples, 0)

  def test_median_rejects_outliers(self):
    drive(self.est, self.clock, 60.0, 3.0, seconds=20.0)
    n = self.est.window_count
    # Two wild samples, as from a multipath jump.
    self.est._errors.append(90.0)
    self.est._errors.append(-120.0)
    self.assertGreater(n, 4)
    self.assertAlmostEqual(self.est.bias_deg, 3.0, places=6)

  def test_window_is_bounded(self):
    est = HeadingBiasEstimator(time_fn=self.clock, window_n=5)
    drive(est, self.clock, 0.0, 1.0, seconds=10.0)
    drive(est, self.clock, 0.0, 9.0, seconds=10.0, start=(0.0, 5.0))
    self.assertEqual(est.window_count, 5)
    self.assertAlmostEqual(est.bias_deg, 9.0, places=6)
    self.assertGreater(est.total_samples, 5)


class CrossTrackTest(unittest.TestCase):

  # A lane east along y=0, a turn, and the lane back west along y=0.5.
  PATH = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (3.0, 0.5),
          (2.0, 0.5), (1.0, 0.5), (0.0, 0.5)]

  def setUp(self):
    self.clock = FakeClock()
    self.xt = CrossTrackMonitor(time_fn=self.clock)

  def test_signed_cross_track_left_is_positive(self):
    self.assertAlmostEqual(signed_cross_track(0.5, 0.1, (0, 0), (1, 0)), 0.1)
    self.assertAlmostEqual(signed_cross_track(0.5, -0.1, (0, 0), (1, 0)), -0.1)
    # Same point, lane driven the other way: now on the right.
    self.assertAlmostEqual(signed_cross_track(0.5, 0.1, (1, 0), (0, 0)), -0.1)
    # Beyond the end of the segment still measures against the line.
    self.assertAlmostEqual(signed_cross_track(5.0, 0.2, (0, 0), (1, 0)), 0.2)
    self.assertIsNone(signed_cross_track(0.0, 0.0, (1, 1), (1, 1)))

  def test_uses_previous_to_current_segment(self):
    # Target is waypoint 2, so the lane line is waypoint 1 -> 2.
    self.assertAlmostEqual(self.xt.update(1.5, -0.04, self.PATH, 2), -0.04)
    self.assertEqual(self.xt.status, "ok")
    self.assertTrue(self.xt.on_lane)

  def test_not_the_segment_ahead(self):
    # Target is waypoint 3, the end of the eastbound stripe. The lane line is
    # (2,0) -> (3,0); the segment ahead is the turn (3,0) -> (3,0.5), against
    # which this point would read +0.5 m.
    self.assertAlmostEqual(self.xt.update(2.5, -0.04, self.PATH, 3), -0.04)

  def test_first_segment_and_turn_are_not_on_lane(self):
    self.assertIsNone(self.xt.update(0.0, 0.0, self.PATH, 0))
    self.assertEqual(self.xt.status, "heading to first waypoint")
    # Waypoint 1 has no segment before its own, so no lane yet.
    self.xt.update(0.5, 0.01, self.PATH, 1)
    self.assertEqual(self.xt.status, "turning onto lane")
    # The turn segment (3,0) -> (3,0.5) and the first leg back are excluded.
    self.xt.update(3.0, 0.2, self.PATH, 4)
    self.assertEqual(self.xt.status, "turning onto lane")
    self.xt.update(2.5, 0.45, self.PATH, 5)
    self.assertEqual(self.xt.status, "turning onto lane")
    self.assertEqual(self.xt.stats(), (None, None, 0))
    # Second leg of the westbound lane counts; the robot is 5 cm north of
    # y=0.5, which is to the RIGHT when driving west.
    self.assertAlmostEqual(self.xt.update(1.5, 0.55, self.PATH, 6), -0.05)
    self.assertEqual(self.xt.status, "ok")

  def test_rms_and_max_over_window(self):
    for v in (0.03, -0.04, 0.0, 0.05):
      self.xt.update(1.5, v, self.PATH, 2)
      self.clock.advance(TICK_S)
    rms, max_abs, n = self.xt.stats()
    self.assertEqual(n, 4)
    self.assertAlmostEqual(rms, math.sqrt((0.03**2 + 0.04**2 + 0.05**2) / 4))
    self.assertAlmostEqual(max_abs, 0.05)

  def test_window_expires_old_samples(self):
    self.xt.update(1.5, 0.3, self.PATH, 2)
    self.clock.advance(track_monitor.CROSS_TRACK_WINDOW_S + 1.0)
    self.xt.update(1.5, 0.01, self.PATH, 2)
    rms, max_abs, n = self.xt.stats()
    self.assertEqual(n, 1)
    self.assertAlmostEqual(max_abs, 0.01)

  def test_goes_stale_when_navigation_stops(self):
    self.xt.update(1.5, 0.02, self.PATH, 2)
    self.assertTrue(self.xt.status_fields()["xt_valid"])
    self.clock.advance(track_monitor.CROSS_TRACK_STALE_S + 0.1)
    fields = self.xt.status_fields()
    self.assertEqual(fields["xt_status"], "not navigating")
    self.assertFalse(fields["xt_valid"])
    self.assertIsNone(fields["xt_now_m"])
    # The recent statistics survive a pause.
    self.assertEqual(fields["xt_n"], 1)

  def test_no_path(self):
    self.assertIsNone(self.xt.update(0.0, 0.0, [], 0))
    self.assertEqual(self.xt.status, "no path")
    self.assertIsNone(self.xt.update(0.0, 0.0, self.PATH, len(self.PATH)))
    self.assertEqual(self.xt.status, "path complete")

  def test_initial_status(self):
    self.assertEqual(self.xt.status_fields()["xt_status"], "not navigating")

  def test_invalid_reason_ages_out(self):
    # Start Search then Stop before the first waypoint: the reason must not
    # stay on the panel while parked.
    self.xt.update(0.0, 0.0, self.PATH, 0)
    self.assertEqual(self.xt.status, "heading to first waypoint")
    self.clock.advance(track_monitor.CROSS_TRACK_STALE_S + 0.1)
    self.assertEqual(self.xt.status, "not navigating")


class TrackMonitorSummaryTest(unittest.TestCase):

  def setUp(self):
    self.clock = FakeClock()
    self.mon = TrackMonitor(time_fn=self.clock)

  def test_quiet_when_nothing_measured(self):
    with self.assertNoLogs(track_monitor.logger, level=logging.INFO):
      for _ in range(100):
        self.assertIsNone(self.mon.maybe_log_summary())
        self.clock.advance(1.0)

  def test_logs_once_per_interval_while_measuring(self):
    self.mon.maybe_log_summary()  # arms the interval
    lines = []
    with self.assertLogs(track_monitor.logger, level=logging.INFO) as logs:
      for _ in range(4):
        drive(self.mon.heading, self.clock, 90.0, -2.0, seconds=5.0,
              heading_correction_deg=-155.1)
        self.mon.cross_track.update(1.5, 0.02, CrossTrackTest.PATH, 2)
        self.clock.advance(5.0)
        line = self.mon.maybe_log_summary()
        if line:
          lines.append(line)
    self.assertEqual(len(lines), len(logs.records))
    self.assertGreaterEqual(len(lines), 2)
    self.assertIn("heading bias -2.0 deg", lines[0])
    self.assertIn("course 90 deg", lines[0])
    self.assertIn("would be -153.1", lines[0])
    self.assertIn("cross-track now +0.020 m", lines[0])

  def test_not_logged_every_tick(self):
    # Called every 0.2 s tick for 40 s of measuring: one line per 10 s.
    est = self.mon.heading
    self.mon.maybe_log_summary()  # arms the interval
    lines = 0
    y = 0.0
    with self.assertLogs(track_monitor.logger, level=logging.INFO):
      for _ in range(200):
        est.update(0.0, y, compass_to_enu_rad(0.0), GOOD_FIX, 1, mode="scan")
        if self.mon.maybe_log_summary():
          lines += 1
        self.clock.advance(TICK_S)
        y += 0.2 * TICK_S
    self.assertIn(lines, (3, 4))

  def test_status_merges_both_monitors(self):
    status = self.mon.status()
    self.assertIn("hb_status", status)
    self.assertIn("xt_status", status)


if __name__ == "__main__":
  unittest.main()
