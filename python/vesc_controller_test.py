"""Unit tests for the VESCController hardware wrapper and helpers in vesc.py.

vesc_test.py covers the two motion drivers against a fake drivetrain. This
file covers the layer underneath: the odometry conversion from tachometer
ticks, the m/s -> RPM curve, the Bridge call shapes (which VESC id, which
scaling) and the module-level tuning constants. Bridge is patched to a
recorder; nothing here talks to hardware.

Needs python/dev on sys.path for the `arduino` stub package.

    cd python && dev/.venv/bin/python -m unittest vesc_controller_test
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

import vesc  # noqa: E402
from vesc import DriveLinearDistance, VESCController, _cfg_float, clamp, sign, wrap_pi  # noqa: E402

LEFT_ID, RIGHT_ID = 55, 0
RPM_SCALE = 15  # set_rpm_* multiplies the wheel RPM by this before the Bridge


class FakeClock:

  def __init__(self):
    self.t = 1000.0

  def __call__(self):
    return self.t

  def advance(self, seconds):
    self.t += seconds


class FakeBridge:

  def __init__(self):
    self.calls = []
    self.returns = {}

  def call(self, name, *args):
    self.calls.append((name,) + args)
    return self.returns.get(name, None)


class HelpersTest(unittest.TestCase):

  def test_sign(self):
    self.assertEqual([sign(-2.5), sign(0), sign(0.0), sign(3)], [-1, 0, 0, 1])

  def test_clamp(self):
    self.assertEqual(clamp(5, 0, 1), 1)
    self.assertEqual(clamp(-5, 0, 1), 0)
    self.assertEqual(clamp(0.5, 0, 1), 0.5)

  def test_wrap_pi(self):
    self.assertAlmostEqual(wrap_pi(0.0), 0.0)
    self.assertAlmostEqual(wrap_pi(math.pi + 0.1), -math.pi + 0.1)
    self.assertAlmostEqual(wrap_pi(-math.pi - 0.1), math.pi - 0.1)
    self.assertAlmostEqual(wrap_pi(4 * math.pi + 0.2), 0.2)

  def test_cfg_float_reads_and_coerces(self):
    self.assertEqual(_cfg_float({"k": "2.5"}, "k"), 2.5)
    self.assertIsInstance(_cfg_float({"k": 3}, "k"), float)

  def test_cfg_float_default_for_missing_or_none(self):
    self.assertEqual(_cfg_float({}, "k", 7), 7.0)
    self.assertEqual(_cfg_float({"k": None}, "k", 7), 7.0)

  def test_cfg_float_missing_without_default_raises(self):
    with self.assertRaisesRegex(KeyError, "Missing config parameter: k"):
      _cfg_float({}, "k")


class VESCControllerTest(unittest.TestCase):

  def setUp(self):
    self.bridge = FakeBridge()
    patcher = mock.patch.object(vesc, "Bridge", self.bridge)
    patcher.start()
    self.addCleanup(patcher.stop)
    # set_parameters() rewrites module globals; put them back afterwards.
    saved = {n: getattr(vesc, n) for n in
             ("LEFT_CONSTANT_A", "LEFT_CONSTANT_B", "RIGHT_CONSTANT_A", "RIGHT_CONSTANT_B")}
    self.addCleanup(lambda: [setattr(vesc, n, v) for n, v in saved.items()])
    self.c = VESCController(wheel_diameter=0.2, tachometer_calibration=100)

  def tacho(self, left, right):
    self.bridge.returns["getTachometerReadingLeft"] = left
    self.bridge.returns["getTachometerReadingRight"] = right

  def test_geometry(self):
    self.assertAlmostEqual(self.c.wheel_circumference, 0.2 * math.pi)
    self.assertAlmostEqual(self.c.tachometer_m_per_tick, 0.2 * math.pi / 100)
    d = VESCController()
    self.assertEqual((d.wheel_diameter, d.tachometer_calibration), (0.165, 90))

  def test_distance_is_delta_ticks_times_m_per_tick(self):
    m = self.c.tachometer_m_per_tick
    self.tacho(100, 50)
    dl, dr = self.c.distance_travelled_since_last_sample()
    self.assertAlmostEqual(dl, 100 * m)
    self.assertAlmostEqual(dr, 50 * m)
    # Second sample only reports what moved since the first.
    self.tacho(110, 40)
    dl, dr = self.c.distance_travelled_since_last_sample()
    self.assertAlmostEqual(dl, 10 * m)
    self.assertAlmostEqual(dr, -10 * m)
    self.assertEqual((self.c.last_tachometer_left, self.c.last_tachometer_right), (110, 40))

  def test_an_impossible_step_is_dropped_and_rebaselined(self):
    """A step no wheel could make is a bad read: report 0, measure from the new reading."""
    clock = FakeClock()
    c = VESCController(wheel_diameter=0.2, tachometer_calibration=100, time_fn=clock)
    m = c.tachometer_m_per_tick
    self.tacho(1000, 1000)
    c.distance_travelled_since_last_sample()
    clock.advance(0.1)  # limit = 0.5 + 2.0 * 0.1 = 0.7 m, about 111 ticks
    self.tacho(1010, -3000)  # right "moved" 25 m in 0.1 s
    with self.assertLogs("vesc", level="WARNING") as logs:
      dl, dr = c.distance_travelled_since_last_sample()
    self.assertAlmostEqual(dl, 10 * m)
    self.assertEqual(dr, 0.0)
    self.assertIn("right-wheel", logs.output[0])
    # The bad reading is the new baseline, so later steps are real again.
    clock.advance(0.1)
    self.tacho(1020, -2990)
    dl, dr = c.distance_travelled_since_last_sample()
    self.assertAlmostEqual(dl, 10 * m)
    self.assertAlmostEqual(dr, 10 * m)

  def test_step_limit_grows_with_time_since_the_last_sample(self):
    """A long gap between samples (a drive's start() after idling) is not flagged."""
    clock = FakeClock()
    c = VESCController(wheel_diameter=0.2, tachometer_calibration=100, time_fn=clock)
    m = c.tachometer_m_per_tick
    self.tacho(0, 0)
    c.distance_travelled_since_last_sample()
    clock.advance(60.0)  # a minute of SCANNING: limit 120.5 m
    self.tacho(5000, 5000)  # ~31 m
    with self.assertNoLogs("vesc", level="WARNING"):
      dl, dr = c.distance_travelled_since_last_sample()
    self.assertAlmostEqual(dl, 5000 * m)
    self.assertAlmostEqual(dr, 5000 * m)

  def test_swapped_baseline_does_not_send_a_drive_off(self):
    """The manual-forward runaway: the wheels' readings swap inside start()'s baseline.

    A late left reply is taken as the right wheel's reading in start(), so
    the baseline is (L, L); every later read is swapped, (R, L). Measured
    from that baseline the left wheel is R - L behind - here about -25 m -
    and a 0.5 m drive asked for full speed. Rejecting the jump keeps the
    drive measured from where it really started.
    """
    clock = FakeClock()
    c = VESCController(wheel_diameter=0.2, tachometer_calibration=100, time_fn=clock)
    left, right = 1000, -3000  # turning in place pushed the counts 25 m apart
    self.tacho(left, right)
    c.distance_travelled_since_last_sample()  # an earlier drive's last sample
    clock.advance(5.0)
    driver = DriveLinearDistance(c, time_fn=clock)
    driver.set_parameters({"linear_kp": 0.15, "linear_ki": 0.1, "linear_kd": 0.0,
                           "linear_v_max": 1.0, "linear_v_min": 0.0, "linear_a_max": 0.05,
                           "linear_v_i_max": 0.5, "linear_k_yaw": 0.0})
    self.tacho(left, left)  # the swap starts in the baseline read
    driver.start(0.5)
    clock.advance(0.1)
    self.tacho(right, left)  # and every read after it is swapped
    with self.assertLogs("vesc", level="WARNING"):
      self.assertFalse(driver.update())
    self.assertAlmostEqual(driver.left_traveled + driver.right_traveled, 0.0)
    speed = [call for call in self.bridge.calls if call[0] == "setRPM"]
    # sqrt(2 * a_max * 0.5) = 0.22 m/s is the most a 0.5 m drive may ask for.
    max_rpm = 0.23 * vesc.LEFT_CONSTANT_A * RPM_SCALE
    self.assertTrue(speed)
    self.assertTrue(all(abs(call[1]) <= max_rpm for call in speed), speed)

  def test_distance_reads_both_tachometers_from_the_bridge(self):
    self.tacho(0, 0)
    self.c.distance_travelled_since_last_sample()
    self.assertEqual(self.bridge.calls,
                     [("getTachometerReadingLeft",), ("getTachometerReadingRight",)])

  def test_per_wheel_setters_target_the_right_vesc_id(self):
    self.c.set_current_left(1.5)
    self.c.set_duty_left(0.3)
    self.c.set_rpm_left(100)
    self.c.set_current_right(2.5)
    self.c.set_duty_right(0.4)
    self.c.set_rpm_right(200)
    self.assertEqual(self.bridge.calls, [
      ("setCurrent", 1.5, LEFT_ID), ("setDuty", 0.3, LEFT_ID), ("setRPM", 100 * RPM_SCALE, LEFT_ID),
      ("setCurrent", 2.5, RIGHT_ID), ("setDuty", 0.4, RIGHT_ID), ("setRPM", 200 * RPM_SCALE, RIGHT_ID),
    ])

  def test_speed_curve_is_quadratic_and_signed(self):
    a, b = vesc.LEFT_CONSTANT_A, vesc.LEFT_CONSTANT_B
    self.c.set_speed_m_per_s(0.5, -0.5)
    expected = (a * 0.5 + b * 0.25) * RPM_SCALE
    self.assertEqual(self.bridge.calls[0][0], "setRPM")
    self.assertAlmostEqual(self.bridge.calls[0][1], expected)
    self.assertEqual(self.bridge.calls[0][2], LEFT_ID)
    self.assertAlmostEqual(self.bridge.calls[1][1], -expected)
    self.assertEqual(self.bridge.calls[1][2], RIGHT_ID)

  def test_release_commands_zero_current_on_both_wheels(self):
    self.c.release()
    self.assertEqual(self.bridge.calls, [("setCurrent", 0.0, LEFT_ID), ("setCurrent", 0.0, RIGHT_ID)])

  def test_stop_commands_zero_rpm_on_both_wheels(self):
    self.c.stop()
    self.assertEqual(self.bridge.calls, [("setRPM", 0, LEFT_ID), ("setRPM", 0, RIGHT_ID)])

  def test_set_parameters_updates_the_curve_constants(self):
    before_b = vesc.RIGHT_CONSTANT_B
    self.c.set_parameters({"LEFT_CONSTANT_A": "10", "LEFT_CONSTANT_B": 0,
                           "RIGHT_CONSTANT_A": 20, "RIGHT_CONSTANT_B": None})
    self.assertEqual((vesc.LEFT_CONSTANT_A, vesc.LEFT_CONSTANT_B), (10.0, 0.0))
    self.assertEqual(vesc.RIGHT_CONSTANT_A, 20.0)
    self.assertEqual(vesc.RIGHT_CONSTANT_B, before_b, "None keeps the previous value")
    self.c.set_speed_m_per_s(1.0, 1.0)
    self.assertAlmostEqual(self.bridge.calls[0][1], 10.0 * RPM_SCALE)
    self.assertAlmostEqual(self.bridge.calls[1][1], (20.0 + before_b) * RPM_SCALE)

  def test_set_parameters_ignores_unrelated_keys(self):
    before = (vesc.LEFT_CONSTANT_A, vesc.LEFT_CONSTANT_B, vesc.RIGHT_CONSTANT_A, vesc.RIGHT_CONSTANT_B)
    self.c.set_parameters({"desired_velocity": 0.3})
    self.assertEqual(before, (vesc.LEFT_CONSTANT_A, vesc.LEFT_CONSTANT_B,
                              vesc.RIGHT_CONSTANT_A, vesc.RIGHT_CONSTANT_B))


if __name__ == "__main__":
  unittest.main()
