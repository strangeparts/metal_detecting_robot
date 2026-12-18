"""Unit tests for VESCController and the motion drivers in vesc.py.

Uses an injected clock and a fake drivetrain, so timeouts are exercised by
advancing time rather than waiting for it. Needs python/dev on sys.path for
the `arduino` stub package that vesc.py imports at module load.

    cd python && dev/.venv/bin/python -m unittest vesc_test
"""

import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "dev"), HERE):
  if path not in sys.path:
    sys.path.insert(0, path)

import vesc as vesc_module  # noqa: E402
from vesc import DriveLinearDistance, RotateToYaw, VESCController  # noqa: E402


class FakeClock:

  def __init__(self):
    self.t = 1000.0

  def __call__(self):
    return self.t

  def advance(self, seconds):
    self.t += seconds


class FakeDrivetrain:
  """Reports the same per-wheel delta on every sample and records commands."""

  def __init__(self, dl=0.0, dr=0.0):
    self.dl = dl
    self.dr = dr
    self.calls = []

  def distance_travelled_since_last_sample(self):
    return self.dl, self.dr

  def set_speed_m_per_s(self, speed_left, speed_right):
    self.calls.append(("speed", speed_left, speed_right))

  def stop(self):
    self.calls.append(("stop",))


class CfgFloatTest(unittest.TestCase):
  """The default argument has to tell "no default" apart from "None"."""

  def test_reads_and_coerces_a_present_value(self):
    self.assertEqual(vesc_module._cfg_float({"k": "1.5"}, "k", 9.0), 1.5)

  def test_falls_back_to_the_default(self):
    self.assertEqual(vesc_module._cfg_float({}, "k", 9.0), 9.0)

  def test_a_none_default_comes_back_as_none(self):
    self.assertIsNone(vesc_module._cfg_float({}, "k", None))

  def test_no_default_still_raises(self):
    with self.assertRaises(KeyError):
      vesc_module._cfg_float({}, "k")


class VESCControllerTest(unittest.TestCase):
  """The odometry geometry the UI exposes has to reach the odometry."""

  def test_set_parameters_recomputes_m_per_tick(self):
    vesc = VESCController()
    vesc.set_parameters({"wheel_diameter": "0.2", "tachometer_calibration": "100"})
    self.assertEqual(vesc.wheel_diameter, 0.2)
    self.assertEqual(vesc.tachometer_calibration, 100.0)
    self.assertAlmostEqual(vesc.wheel_circumference, 0.2 * math.pi, places=9)
    self.assertAlmostEqual(vesc.tachometer_m_per_tick, 0.2 * math.pi / 100, places=9)

  def test_set_parameters_keeps_geometry_when_absent(self):
    vesc = VESCController()
    vesc.set_parameters({})
    self.assertEqual(vesc.wheel_diameter, 0.165)
    self.assertEqual(vesc.tachometer_calibration, 90)
    self.assertAlmostEqual(vesc.tachometer_m_per_tick, 0.165 * math.pi / 90, places=9)

  def test_zero_calibration_is_refused_not_raised(self):
    """A mistyped 0 must not divide by zero.

    Raising here would abort the caller's whole fan-out - the PID drivers,
    the watchdog, the heading correction - and the bad value would still
    reach saved_parameters.json via the UI's separate save message, taking
    the next boot's restore down with it.
    """
    vesc = VESCController()
    vesc.set_parameters({"wheel_diameter": "0.2", "tachometer_calibration": "0"})
    self.assertEqual(vesc.wheel_diameter, 0.165)
    self.assertEqual(vesc.tachometer_calibration, 90)
    self.assertAlmostEqual(vesc.tachometer_m_per_tick, 0.165 * math.pi / 90, places=9)

  def test_zero_wheel_diameter_is_refused(self):
    """0 here raises nothing; it silently zeroes the odometry.

    tachometer_m_per_tick would become 0.0, so the wheels report no travel
    and every linear move runs to its timeout instead of completing.
    """
    vesc = VESCController()
    vesc.set_parameters({"wheel_diameter": "0", "tachometer_calibration": "100"})
    self.assertEqual(vesc.wheel_diameter, 0.165)
    self.assertEqual(vesc.tachometer_calibration, 90)
    self.assertAlmostEqual(vesc.tachometer_m_per_tick, 0.165 * math.pi / 90, places=9)

  def test_refused_geometry_does_not_block_the_rest_of_set_parameters(self):
    """The odometry block sits first, so a raise there would eat the rest."""
    # LEFT_CONSTANT_A is a module global; put it back for the next test.
    self.addCleanup(setattr, vesc_module, "LEFT_CONSTANT_A", vesc_module.LEFT_CONSTANT_A)
    vesc = VESCController()
    vesc.set_parameters({"tachometer_calibration": "0", "LEFT_CONSTANT_A": "50.0"})
    self.assertEqual(vesc_module.LEFT_CONSTANT_A, 50.0)


class DriveLinearDistanceTest(unittest.TestCase):

  def setUp(self):
    self.clock = FakeClock()

  def test_reaches_target_and_finishes(self):
    wheels = FakeDrivetrain(dl=0.5, dr=0.5)
    driver = DriveLinearDistance(wheels, time_fn=self.clock)
    driver.start(1.0)
    self.clock.advance(0.05)
    self.assertFalse(driver.update())  # 0.5 m travelled, 0.5 m to go
    self.clock.advance(0.05)
    self.assertTrue(driver.update())   # 1.0 m travelled: done
    self.assertFalse(driver.timed_out)
    self.assertFalse(driver.active)
    self.assertEqual(wheels.calls[-1], ("stop",))

  def test_stuck_wheels_time_out(self):
    wheels = FakeDrivetrain()
    driver = DriveLinearDistance(wheels, time_fn=self.clock)
    driver.timeout_s = 10.0
    driver.start(1.0)
    self.clock.advance(0.05)
    self.assertFalse(driver.update())
    self.clock.advance(9.9)
    self.assertFalse(driver.update())  # 9.95 s: still inside the timeout
    self.clock.advance(0.1)
    self.assertTrue(driver.update())   # 10.05 s: gave up
    self.assertTrue(driver.timed_out)
    self.assertFalse(driver.active)
    self.assertEqual(wheels.calls[-1], ("stop",))

  def test_zero_timeout_disables_it(self):
    wheels = FakeDrivetrain()
    driver = DriveLinearDistance(wheels, time_fn=self.clock)
    driver.timeout_s = 0.0
    driver.start(1.0)
    self.clock.advance(1000.0)
    self.assertFalse(driver.update())
    self.assertFalse(driver.timed_out)

  def test_start_clears_timed_out(self):
    wheels = FakeDrivetrain()
    driver = DriveLinearDistance(wheels, time_fn=self.clock)
    driver.timeout_s = 1.0
    driver.start(1.0)
    self.clock.advance(2.0)
    driver.update()
    self.assertTrue(driver.timed_out)
    driver.start(1.0)
    self.assertFalse(driver.timed_out)
    self.assertTrue(driver.active)

  def test_set_parameters_reads_linear_timeout_s(self):
    driver = DriveLinearDistance(FakeDrivetrain(), time_fn=self.clock)
    driver.set_parameters({"linear_timeout_s": "4.5"})
    self.assertEqual(driver.timeout_s, 4.5)

  def test_set_parameters_keeps_timeout_when_absent(self):
    driver = DriveLinearDistance(FakeDrivetrain(), time_fn=self.clock)
    driver.set_parameters({})
    self.assertEqual(driver.timeout_s, 30.0)

  def test_set_parameters_reads_dt_max(self):
    driver = DriveLinearDistance(FakeDrivetrain(), time_fn=self.clock)
    driver.set_parameters({"dt_max": "0.3"})
    self.assertEqual(driver.dt_max, 0.3)

  def test_set_parameters_keeps_dt_max_when_absent(self):
    driver = DriveLinearDistance(FakeDrivetrain(), time_fn=self.clock)
    driver.set_parameters({})
    self.assertEqual(driver.dt_max, 0.05)

  def test_a_disabled_clamp_survives_set_parameters(self):
    """dt_max=None is the documented way to disable the clamp entirely.

    update() honours it, so set_parameters must not turn it into a
    KeyError on its way past _cfg_float.
    """
    driver = DriveLinearDistance(FakeDrivetrain(), time_fn=self.clock, dt_max=None)
    driver.set_parameters({})
    self.assertIsNone(driver.dt_max)


class RotateToYawTest(unittest.TestCase):

  def setUp(self):
    self.clock = FakeClock()

  def test_relative_turn_finishes_on_wheel_odometry(self):
    # (dr - dl) / track_width = 0.1166 / 0.583 = 0.2 rad per sample.
    wheels = FakeDrivetrain(dl=-0.0583, dr=0.0583)
    driver = RotateToYaw(wheels, track_width_m=0.583, time_fn=self.clock)
    driver.start_relative(0.2)
    self.clock.advance(0.05)
    self.assertTrue(driver.update())
    self.assertFalse(driver.timed_out)
    self.assertEqual(wheels.calls[-1], ("stop",))

  def test_frozen_heading_times_out(self):
    wheels = FakeDrivetrain()
    driver = RotateToYaw(wheels, track_width_m=0.583, get_yaw=lambda: 0.0, time_fn=self.clock)
    driver.timeout_s = 10.0
    driver.start_heading(0.5)
    self.clock.advance(0.05)
    self.assertFalse(driver.update())
    self.clock.advance(10.0)
    self.assertTrue(driver.update())
    self.assertTrue(driver.timed_out)
    self.assertFalse(driver.active)
    self.assertEqual(wheels.calls[-1], ("stop",))

  def test_zero_timeout_disables_it(self):
    wheels = FakeDrivetrain()
    driver = RotateToYaw(wheels, track_width_m=0.583, get_yaw=lambda: 0.0, time_fn=self.clock)
    driver.timeout_s = 0.0
    driver.start_heading(0.5)
    self.clock.advance(1000.0)
    self.assertFalse(driver.update())
    self.assertFalse(driver.timed_out)

  def test_set_parameters_reads_rot_timeout_s(self):
    driver = RotateToYaw(FakeDrivetrain(), track_width_m=0.583, time_fn=self.clock)
    driver.set_parameters({"rot_timeout_s": "3"})
    self.assertEqual(driver.timeout_s, 3.0)

  def test_set_parameters_reads_dt_max(self):
    driver = RotateToYaw(FakeDrivetrain(), track_width_m=0.583, time_fn=self.clock)
    driver.set_parameters({"dt_max": "0.3"})
    self.assertEqual(driver.dt_max, 0.3)

  def test_set_parameters_keeps_dt_max_when_absent(self):
    driver = RotateToYaw(FakeDrivetrain(), track_width_m=0.583, time_fn=self.clock)
    driver.set_parameters({})
    self.assertEqual(driver.dt_max, 0.05)

  def test_a_disabled_clamp_survives_set_parameters(self):
    driver = RotateToYaw(FakeDrivetrain(), track_width_m=0.583, time_fn=self.clock, dt_max=None)
    driver.set_parameters({})
    self.assertIsNone(driver.dt_max)

  # --- track width --------------------------------------------------------

  def relative_turn_yaw(self, driver, ticks):
    """Start a turn too large to finish and return yaw_est after `ticks`."""
    driver.start_relative(math.pi / 2)
    for _ in range(ticks):
      self.clock.advance(0.05)
      self.assertFalse(driver.update())
    return driver.yaw_est

  def test_set_parameters_reads_track_width(self):
    driver = RotateToYaw(FakeDrivetrain(), track_width_m=0.583, time_fn=self.clock)
    driver.set_parameters({"track_width": "0.6"})
    self.assertEqual(driver.track_width_m, 0.6)

  def test_set_parameters_keeps_track_width_when_absent(self):
    driver = RotateToYaw(FakeDrivetrain(), track_width_m=0.583, time_fn=self.clock)
    driver.set_parameters({})
    self.assertEqual(driver.track_width_m, 0.583)

  def test_set_parameters_rejects_a_non_positive_track_width(self):
    driver = RotateToYaw(FakeDrivetrain(), track_width_m=0.583, time_fn=self.clock)
    for bad in (0, "0", -0.5, float("nan"), float("inf")):
      with self.subTest(track_width=bad):
        with self.assertLogs("vesc", level="WARNING"):
          driver.set_parameters({"track_width": bad})
        self.assertEqual(driver.track_width_m, 0.583)

  def test_relative_turn_integrates_odometry_over_the_configured_width(self):
    """The same wheel travel is a smaller angle on a wider robot."""
    # 0.06 m of differential travel per tick: 0.06 / 0.6 = 0.1 rad, against
    # 0.06 / 0.583 = 0.1029 rad on the seed width.
    seeded = RotateToYaw(FakeDrivetrain(dl=-0.03, dr=0.03), track_width_m=0.583, time_fn=self.clock)
    configured = RotateToYaw(FakeDrivetrain(dl=-0.03, dr=0.03), track_width_m=0.583, time_fn=self.clock)
    configured.set_parameters({"track_width": 0.6})

    self.assertAlmostEqual(self.relative_turn_yaw(seeded, 3), 3 * 0.06 / 0.583)
    self.assertAlmostEqual(self.relative_turn_yaw(configured, 3), 3 * 0.06 / 0.6)

  def test_a_mid_turn_change_applies_from_the_next_tick(self):
    """yaw_est keeps what it measured; only later ticks use the new width."""
    driver = RotateToYaw(FakeDrivetrain(dl=-0.03, dr=0.03), track_width_m=0.6, time_fn=self.clock)
    before = self.relative_turn_yaw(driver, 2)
    self.assertAlmostEqual(before, 2 * 0.06 / 0.6)

    driver.set_parameters({"track_width": 0.5})
    self.assertAlmostEqual(driver.yaw_est, before)  # no rescale, no jump
    self.clock.advance(0.05)
    self.assertFalse(driver.update())
    self.assertAlmostEqual(driver.yaw_est, before + 0.06 / 0.5)

  def test_heading_turn_scales_wheel_speed_by_the_configured_width(self):
    wheels = FakeDrivetrain()
    driver = RotateToYaw(wheels, track_width_m=0.583, get_yaw=lambda: 0.0, time_fn=self.clock)
    driver.set_parameters({"track_width": 0.8, "rot_kp": 1.0, "rot_kd": 0.0, "rot_w_max": 0.5})
    driver.start_heading(1.0)
    self.clock.advance(0.05)
    self.assertFalse(driver.update())
    # w_cmd is capped at rot_w_max; v_turn = w_cmd * track_width / 2.
    self.assertEqual(wheels.calls[-1], ("speed", -0.5 * 0.4, 0.5 * 0.4))


if __name__ == "__main__":
  unittest.main()
