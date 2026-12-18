"""Unit tests for the IMU wrapper in sensors.py.

Bridge is patched to a scripted recorder, and the calibration file path
(a bare filename resolved against the cwd on the bot) is redirected into
a temp dir so no test touches the checkout.

Needs python/dev on sys.path for the `arduino` stub package that
sensors.py imports at module load.

    cd python && dev/.venv/bin/python -m unittest sensors_test
"""

import base64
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

import sensors  # noqa: E402
from sensors import Sensors, correction_to_zero  # noqa: E402


CAL_BLOB = bytes(range(22))
CAL_B64 = base64.b64encode(CAL_BLOB).decode("ascii")  # 32 chars


class FakeBridge:

  def __init__(self):
    self.calls = []
    self.returns = {}

  def call(self, name, *args, **kwargs):
    self.calls.append((name, args))
    return self.returns.get(name, True)


class SensorsTestBase(unittest.TestCase):

  def setUp(self):
    self.bridge = FakeBridge()
    patcher = mock.patch.object(sensors, "Bridge", self.bridge)
    patcher.start()
    self.addCleanup(patcher.stop)
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.cal_path = os.path.join(self.tmp.name, "bno055_cal.bin")
    patcher = mock.patch.object(sensors, "CAL_BIN", self.cal_path)
    patcher.start()
    self.addCleanup(patcher.stop)
    self.s = Sensors()

  def heading(self, raw):
    self.bridge.returns["get_heading"] = raw


class HeadingTest(SensorsTestBase):

  def test_raw_heading_with_no_offset(self):
    self.heading(90.0)
    self.assertAlmostEqual(self.s.get_imu_heading(), math.pi / 2)

  def test_wraps_to_minus_pi_pi(self):
    self.heading(270.0)
    self.assertAlmostEqual(self.s.get_imu_heading(), -math.pi / 2)
    self.heading(180.0)
    self.assertAlmostEqual(abs(self.s.get_imu_heading()), math.pi)

  def test_there_is_no_second_unsaved_offset(self):
    # Zero Heading used to set an in-memory heading_offset that was lost on
    # restart. The correction is now the only offset.
    self.assertFalse(hasattr(self.s, "heading_offset"))
    self.assertFalse(hasattr(self.s, "zero_heading"))

  def test_heading_correction_is_added_and_coerced(self):
    self.s.set_heading_correction("15")
    self.assertEqual(self.s.heading_correction_deg, 15.0)
    self.heading(0.0)
    self.assertAlmostEqual(math.degrees(self.s.get_imu_heading()), 15.0)

  def test_enu_conversion_cardinal_points(self):
    # Compass north -> ENU +90 (north = +Y); east -> 0; south -> -90; west -> 180.
    for raw, enu_deg in ((0.0, 90.0), (90.0, 0.0), (180.0, -90.0), (270.0, 180.0)):
      self.heading(raw)
      got = math.degrees(self.s.get_imu_heading_enu())
      self.assertAlmostEqual(abs(got) if enu_deg == 180.0 else got, enu_deg, places=6, msg=raw)

  def test_enu_uses_the_correction(self):
    self.s.set_heading_correction(-55.0)
    self.heading(45.0)  # 45 - 55 -> compass 350 -> ENU 100
    self.assertAlmostEqual(math.degrees(self.s.get_imu_heading_enu()), 100.0)

  def test_raw_heading_is_uncorrected_and_coerced(self):
    self.s.set_heading_correction(-90.0)
    self.s.set_magnetic_declination(7.7)
    self.heading("123.4")
    self.assertEqual(self.s.get_raw_heading_deg(), 123.4)

  def test_raw_heading_rejects_garbage(self):
    for bad in (float("nan"), float("inf"), None, "x"):
      self.heading(bad)
      with self.assertRaises((ValueError, TypeError), msg=bad):
        self.s.get_raw_heading_deg()

  def test_declination_turns_magnetic_into_true_heading(self):
    # 7.7 deg east: a magnetic-north reading is 7.7 deg clockwise of true
    # north, i.e. compass 7.7, ENU 90 - 7.7 = 82.3.
    self.s.set_magnetic_declination("7.7")
    self.assertEqual(self.s.magnetic_declination_deg, 7.7)
    self.heading(0.0)
    self.assertAlmostEqual(math.degrees(self.s.get_imu_heading()), 7.7)
    self.assertAlmostEqual(math.degrees(self.s.get_imu_heading_enu()), 82.3)

  def test_declination_stacks_with_the_mounting_correction(self):
    # The bot's saved mounting correction is -90; the two add.
    self.s.set_heading_correction(-90.0)
    self.s.set_magnetic_declination(7.7)
    self.heading(90.0)  # compass 90 - 90 + 7.7 = 7.7 -> ENU 82.3
    self.assertAlmostEqual(math.degrees(self.s.get_imu_heading_enu()), 82.3)

  def test_wrap_angle_rad(self):
    self.assertAlmostEqual(self.s._wrap_angle_rad(3 * math.pi), math.pi)
    self.assertAlmostEqual(self.s._wrap_angle_rad(-3 * math.pi), -math.pi)
    self.assertAlmostEqual(self.s._wrap_angle_rad(0.5), 0.5)

  def test_mag_calibration_status_is_int(self):
    self.bridge.returns["get_mag_calibration_status"] = "3"
    self.assertEqual(self.s.get_mag_calibration_status(), 3)


class CorrectionToZeroTest(SensorsTestBase):

  def test_computed_correction(self):
    cases = (
      # raw, declination, expected correction
      (0.0, 0.0, 0.0),
      (90.0, 0.0, -90.0),
      (270.0, 0.0, 90.0),
      (147.4, 7.7, -155.1),     # the bot's 2026-12-02 correction
      (352.3, 7.7, 0.0),        # raw + declination is exactly 360
      (10.0, 7.7, -17.7),
      (350.0, 7.7, 2.3),        # wraps forward past 360
      (172.3, 7.7, 180.0),      # exactly 180 stays +180
      (172.29, 7.7, -179.99),   # just past 180 flips to the negative side
      (0.0, -7.7, 7.7),         # west declination
      (359.999, 0.0, 0.0),      # rounds to 0, never -0.0
      (179.999, 0.0, 180.0),    # rounds onto -180, which must come out as +180
    )
    for raw, decl, want in cases:
      got = correction_to_zero(raw, decl)
      self.assertAlmostEqual(got, want, places=6, msg=(raw, decl))
      self.assertTrue(-180.0 < got <= 180.0, (raw, decl, got))
    self.assertEqual(str(correction_to_zero(359.999, 0.0)), "0.0")

  def test_heading_reads_zero_after_applying_it(self):
    for raw in (0.0, 1.0, 89.5, 147.4, 180.0, 212.6, 359.9):
      for decl in (0.0, 7.7, -12.3):
        self.s.set_magnetic_declination(decl)
        self.heading(raw)
        self.s.set_heading_correction(correction_to_zero(raw, decl))
        compass = math.degrees(self.s.get_imu_heading())
        # Rounding to 0.01 deg leaves at most 0.005 deg of residual.
        self.assertAlmostEqual(compass, 0.0, delta=0.006, msg=(raw, decl))
        # Compass north is ENU +90.
        enu = math.degrees(self.s.get_imu_heading_enu())
        self.assertAlmostEqual(enu, 90.0, delta=0.006, msg=(raw, decl))


class SaveCalibrationTest(SensorsTestBase):

  def setUp(self):
    super().setUp()
    self.bridge.returns["get_mag_calibration_status"] = 3
    self.bridge.returns["get_bno_calibration_b64"] = CAL_B64

  def test_saves_22_bytes_when_fully_calibrated(self):
    with self.assertLogs("sensors", level="INFO") as logs:
      self.assertTrue(self.s.save_imu_calibration_from_arduino())
    self.assertIn("Saved calibration", logs.output[-1])
    with open(self.cal_path, "rb") as f:
      self.assertEqual(f.read(), CAL_BLOB)

  def test_existing_file_is_not_overwritten(self):
    with open(self.cal_path, "wb") as f:
      f.write(b"keep")
    with self.assertLogs("sensors", level="INFO") as logs:
      self.assertFalse(self.s.save_imu_calibration_from_arduino())
    self.assertIn("already exists", logs.output[0])
    with open(self.cal_path, "rb") as f:
      self.assertEqual(f.read(), b"keep")
    self.assertNotIn("get_bno_calibration_b64", [c[0] for c in self.bridge.calls])

  def test_refuses_when_mag_not_fully_calibrated(self):
    self.bridge.returns["get_mag_calibration_status"] = 2
    with self.assertLogs("sensors", level="WARNING") as logs:
      self.assertFalse(self.s.save_imu_calibration_from_arduino())
    self.assertIn("status=2", logs.output[0])
    self.assertFalse(os.path.exists(self.cal_path))

  def test_rejects_non_string_or_wrong_length_payload(self):
    for bad in (None, 42, "short", "x" * 33):
      self.bridge.returns["get_bno_calibration_b64"] = bad
      with self.assertLogs("sensors", level="ERROR") as logs:
        self.assertFalse(self.s.save_imu_calibration_from_arduino(), bad)
      self.assertIn("expected 32-char", logs.output[0])
    self.assertFalse(os.path.exists(self.cal_path))

  def test_rejects_undecodable_base64(self):
    self.bridge.returns["get_bno_calibration_b64"] = "A" * 29 + "==="  # bad padding
    with self.assertLogs("sensors", level="ERROR") as logs:
      self.assertFalse(self.s.save_imu_calibration_from_arduino())
    self.assertIn("decode failed", logs.output[0])

  def test_rejects_decoded_size_other_than_22(self):
    # 32 base64 chars with padding decode to fewer than 24 bytes.
    self.bridge.returns["get_bno_calibration_b64"] = base64.b64encode(bytes(21)).decode() + "AAAA"
    payload = self.bridge.returns["get_bno_calibration_b64"]
    self.assertEqual(len(payload), 32)
    with self.assertLogs("sensors", level="ERROR") as logs:
      self.assertFalse(self.s.save_imu_calibration_from_arduino())
    self.assertIn("!= 22 bytes", logs.output[0])


class RestoreCalibrationTest(SensorsTestBase):

  def test_pushes_saved_blob_to_mcu(self):
    with open(self.cal_path, "wb") as f:
      f.write(CAL_BLOB)
    with self.assertLogs("sensors", level="INFO") as logs:
      self.s.restore_imu_calibration_to_arduino()
    self.assertEqual(self.bridge.calls, [("set_bno_calibration_b64", (CAL_B64,))])
    self.assertIn("OK", logs.output[-1])

  def test_reports_failed_restore(self):
    with open(self.cal_path, "wb") as f:
      f.write(CAL_BLOB)
    self.bridge.returns["set_bno_calibration_b64"] = False
    with self.assertLogs("sensors", level="INFO") as logs:
      self.s.restore_imu_calibration_to_arduino()
    self.assertIn("FAILED", logs.output[-1])

  def test_missing_file_is_a_soft_no(self):
    with self.assertLogs("sensors", level="INFO") as logs:
      self.assertFalse(self.s.restore_imu_calibration_to_arduino())
    self.assertIn("No calibration file", logs.output[0])
    self.assertEqual(self.bridge.calls, [])

  def test_wrong_size_file_is_rejected(self):
    with open(self.cal_path, "wb") as f:
      f.write(b"\x00" * 21)
    with self.assertLogs("sensors", level="ERROR") as logs:
      self.assertFalse(self.s.restore_imu_calibration_to_arduino())
    self.assertIn("21 != 22", logs.output[0])
    self.assertEqual(self.bridge.calls, [])


class RoundtripTest(SensorsTestBase):

  def test_capture_save_and_verify(self):
    self.bridge.returns["capture_calibration_and_get_b64"] = CAL_B64
    self.bridge.returns["verify_calibration_b64"] = True
    with self.assertLogs("sensors", level="INFO") as logs:
      self.assertTrue(self.s.capture_save_and_verify_roundtrip())
    self.assertEqual([c[0] for c in self.bridge.calls],
                     ["capture_calibration_and_get_b64", "verify_calibration_b64"])
    self.assertEqual(self.bridge.calls[1][1], (CAL_B64,))
    with open(self.cal_path, "rb") as f:
      self.assertEqual(f.read(), CAL_BLOB)
    self.assertIn("YES", logs.output[-1])

  def test_mismatch_on_mcu_is_reported(self):
    self.bridge.returns["capture_calibration_and_get_b64"] = CAL_B64
    self.bridge.returns["verify_calibration_b64"] = False
    with self.assertLogs("sensors", level="INFO") as logs:
      self.assertFalse(self.s.capture_save_and_verify_roundtrip())
    self.assertIn("NO", logs.output[-1])

  def test_non_string_capture_fails(self):
    self.bridge.returns["capture_calibration_and_get_b64"] = None
    with self.assertLogs("sensors", level="ERROR"):
      self.assertFalse(self.s.capture_save_and_verify_roundtrip())
    self.assertFalse(os.path.exists(self.cal_path))

  def test_bad_base64_capture_fails(self):
    self.bridge.returns["capture_calibration_and_get_b64"] = "!!!!"
    with self.assertLogs("sensors", level="ERROR"):
      self.assertFalse(self.s.capture_save_and_verify_roundtrip())

  def test_wrong_size_capture_fails(self):
    self.bridge.returns["capture_calibration_and_get_b64"] = base64.b64encode(bytes(5)).decode()
    with self.assertLogs("sensors", level="ERROR") as logs:
      self.assertFalse(self.s.capture_save_and_verify_roundtrip())
    self.assertIn("size 5", logs.output[0])
    self.assertFalse(os.path.exists(self.cal_path))


class HeadingDegToEnuTest(SensorsTestBase):
  """heading_deg_to_enu() converts the raw heading the sketch puts in
  get_gnss_info. It has to agree with get_imu_heading_enu() exactly, or the
  robot would steer differently depending on which sketch is flashed."""

  RAWS = (0.0, 0.5, 45.0, 89.9, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0,
          359.99, 360.0, -10.0, 725.0)

  def assert_agrees_with_get_imu_heading_enu(self):
    for raw in self.RAWS:
      self.heading(raw)
      self.assertEqual(self.s.heading_deg_to_enu(raw), self.s.get_imu_heading_enu(), msg=raw)

  def test_cardinal_points(self):
    for raw, enu_deg in ((0.0, 90.0), (90.0, 0.0), (180.0, -90.0)):
      self.assertAlmostEqual(math.degrees(self.s.heading_deg_to_enu(raw)), enu_deg, places=9, msg=raw)
    self.assertAlmostEqual(abs(self.s.heading_deg_to_enu(270.0)), math.pi, places=9)

  def test_agrees_with_no_correction(self):
    self.assert_agrees_with_get_imu_heading_enu()

  def test_agrees_with_the_bots_correction_and_declination(self):
    # The bot's saved tune: mounting correction -155.1, declination 7.7.
    self.s.set_heading_correction(-155.1)
    self.s.set_magnetic_declination(7.7)
    self.assert_agrees_with_get_imu_heading_enu()
    # And the pipeline is really applied: raw 147.4 -> compass 0 -> ENU 90.
    self.assertAlmostEqual(math.degrees(self.s.heading_deg_to_enu(147.4)), 90.0, places=9)

  def test_makes_no_bridge_call(self):
    self.s.heading_deg_to_enu(42.0)
    self.assertEqual(self.bridge.calls, [])


if __name__ == "__main__":
  unittest.main()
