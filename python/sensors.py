from arduino.app_utils import Bridge
import base64
import logging
import os
import math

logger = logging.getLogger(__name__)

CAL_BIN = "bno055_cal.bin"  # Stores 22 bytes of imu calibration data to be saved from and restored to the imu


def correction_to_zero(raw_heading_deg, magnetic_declination_deg):
  """The heading_correction_deg that makes `raw_heading_deg` read as 0.

  This is what the web UI's Zero Heading button applies: with the robot
  pointed at true north (by a phone compass laid against the body), the
  correction absorbs whatever the IMU mounting adds, so the true-north
  heading reads 0. Normalized to (-180, 180] to match the UI field's range,
  and rounded to 0.01 deg so the field and the save file do not show float
  noise like -147.29999999999998. The rounding leaves at most 0.005 deg of
  residual, far under the IMU's own noise.
  """
  correction = (-(float(raw_heading_deg) + float(magnetic_declination_deg))) % 360.0
  if correction > 180.0:
    correction -= 360.0
  correction = round(correction, 2)
  if correction <= -180.0:  # rounding can land exactly on -180
    correction += 360.0
  return correction + 0.0  # turn a -0.0 into 0.0


class Sensors:
  def __init__(self):
    # Fixed mounting correction (degrees, clockwise-positive in compass terms)
    # for an IMU whose axes don't line up with the chassis. Set from the web
    # UI, either typed in or computed by Zero Heading (correction_to_zero).
    # It is the only offset: Zero Heading used to keep a second, unsaved
    # heading_offset here, which was lost on every restart.
    self.heading_correction_deg = 0.0
    # Magnetic declination (degrees, east-positive). The BNO085's
    # ARVR-stabilized rotation vector is referenced to MAGNETIC north, but
    # positions and waypoints are ENU from pymap3d, i.e. TRUE north. Adding
    # the declination turns the magnetic compass heading into a true one.
    # Kept apart from heading_correction_deg, which is the mounting rotation.
    self.magnetic_declination_deg = 0.0

  def set_heading_correction(self, degrees):
    self.heading_correction_deg = float(degrees)

  def set_magnetic_declination(self, degrees):
    self.magnetic_declination_deg = float(degrees)

  def _true_compass_deg(self, raw_heading):
    """Raw IMU compass heading -> true-north compass heading, in [0, 360)."""
    return (raw_heading + self.heading_correction_deg
            + self.magnetic_declination_deg) % 360.0

  def get_raw_heading_deg(self):
    """The IMU's own compass heading in degrees, before any correction.

    Raises ValueError when the Bridge answers with something that is not a
    finite number, so a caller about to persist a value derived from it
    (Zero Heading) cannot store garbage. Bridge errors propagate as-is.
    """
    raw = float(Bridge.call("get_heading"))
    if not math.isfinite(raw):
      raise ValueError(f"IMU heading is not a finite number: {raw!r}")
    return raw

  def get_imu_heading(self):
    """
    Get the current IMU heading as a true-north compass heading, in radians.
    
    This function retrieves the raw heading from the BNO055 IMU sensor via the Arduino
    bridge, adds the mounting correction and the magnetic declination, and returns
    the result in radians wrapped to the [-π, π] range for optimal angle calculations.
    
    The raw heading from the IMU represents the robot's orientation relative to magnetic
    north, measured in degrees from 0° to 360°. The correction and declination turn
    it into the chassis's heading relative to true north, which is then converted
    to radians for use in mathematical calculations.
    
    Returns:
        float: The adjusted heading in radians, wrapped to [-π, π] range.
               Positive values represent clockwise rotation from true north.
               
    Note:
        The mounting correction is heading_correction_deg, set from the web UI
        (typed in, or computed by the Zero Heading button with the robot
        pointed at true north).
        
    Example:
        >>> sensors = Sensors()
        >>> sensors.set_heading_correction(-155.1)
        >>> heading = sensors.get_imu_heading()  # True-north heading in radians
        >>> print(f"Current heading: {math.degrees(heading):.1f}°")
    """
    raw_heading = Bridge.call("get_heading")
    adjusted_heading_deg = self._true_compass_deg(raw_heading)
    
    # Convert to radians and wrap to [-π, π] range for better angle calculations
    adjusted_heading_rad = math.radians(adjusted_heading_deg)
    adjusted_heading_rad = self._wrap_angle_rad(adjusted_heading_rad)
    
    # Debug logging
    #print(f"DEBUG: raw={raw_heading:.1f}°, correction={self.heading_correction_deg:.1f}°, final_deg={adjusted_heading_deg:.1f}°, final_rad={adjusted_heading_rad:.3f}")
    
    return adjusted_heading_rad

  def get_imu_heading_enu(self):
    """
    Get the current IMU heading converted to ENU (East-North-Up) coordinate system.
    
    This function retrieves the raw heading from the BNO055 IMU sensor, applies the
    mounting correction, and converts from magnetic north to ENU coordinates. ENU is a 
    right-handed coordinate system where:
    - East is the positive X-axis (0°)
    - North is the positive Y-axis (90°)
    - Up is the positive Z-axis
    
    The function performs proper coordinate system conversion from magnetic north
    (where 0° = North, 90° = East) to ENU coordinates (where 0° = East, 90° = North).
    
    Magnetic declination (magnetic_declination_deg) is added before the ENU
    conversion, so the result is referenced to TRUE north like the GPS
    positions it is compared against.
    
    Returns:
        float: The heading in radians relative to ENU coordinate system, wrapped to [-π, π].
               - 0 radians = East (positive X-axis)
               - π/2 radians = North (positive Y-axis)  
               - π radians = West (negative X-axis)
               - -π/2 radians = South (negative Y-axis)
               
    Note:
        This function is used by the pathfinding controller and state machine for
        navigation calculations. The ENU coordinate system is standard for robotics
        and GPS applications.
        
    Example:
        >>> sensors = Sensors()
        >>> enu_heading = sensors.get_imu_heading_enu()
        >>> print(f"ENU heading: {math.degrees(enu_heading):.1f}°")
        >>> # If robot is facing North: enu_heading ≈ 1.57 radians (90°)
    """
    raw_heading = Bridge.call("get_heading")
    adjusted_heading_deg = self._true_compass_deg(raw_heading)
    
    # Convert to radians and wrap to [-π, π] range
    adjusted_heading_rad = math.radians(adjusted_heading_deg)
    adjusted_heading_rad = self._wrap_angle_rad(adjusted_heading_rad)
    
    # Convert from magnetic north to ENU coordinates
    # Magnetic north: 0° = North, 90° = East, 180° = South, 270° = West
    # ENU: 0° = East, 90° = North, 180° = West, 270° = South
    # Conversion: ENU_heading = (90° - magnetic_heading) % 360°
    # In radians: ENU_heading = (π/2 - magnetic_heading) % 2π
    
    # Convert from magnetic north to ENU
    enu_heading_rad = (math.pi/2 - adjusted_heading_rad) % (2 * math.pi)
    
    # Wrap to [-π, π] range
    enu_heading_rad = self._wrap_angle_rad(enu_heading_rad)

    return enu_heading_rad

  def heading_deg_to_enu(self, raw_heading_deg):
    """
    Raw compass degrees -> ENU radians, for a raw heading that did not come
    from get_heading.

    The sketch folds its raw heading into get_gnss_info as "heading", so
    update_position_tracking can skip the get_heading round-trip. This gives
    that value exactly the treatment get_imu_heading_enu() gives its own read:
    the same _true_compass_deg (mounting correction and declination), then
    the same ENU conversion. sensors_test pins the two against each other.

    Returns:
        float: The heading in radians relative to ENU, wrapped to [-π, π].
    """
    adjusted_heading_rad = self._wrap_angle_rad(math.radians(self._true_compass_deg(raw_heading_deg)))
    return self._wrap_angle_rad((math.pi/2 - adjusted_heading_rad) % (2 * math.pi))

  def _wrap_angle_rad(self, angle_rad):
    """Wrap angle to [-π, π] range"""
    while angle_rad > math.pi:
      angle_rad -= 2 * math.pi
    while angle_rad < -math.pi:
      angle_rad += 2 * math.pi
    return angle_rad

  def get_mag_calibration_status(self):
    return int(Bridge.call("get_mag_calibration_status"))

  def save_imu_calibration_from_arduino(self):
    """Save IMU calibration when magnetometer status is 3 (fully calibrated)."""
    mag = self.get_mag_calibration_status()
    if os.path.exists(CAL_BIN):
      logger.info("Calibration file already exists at %s; not overwriting.", CAL_BIN)
      return False
    if mag != 3:
      logger.warning("Mag not fully calibrated (status=%s); not saving.", mag)
      return False
    b64 = Bridge.call("get_bno_calibration_b64")  # expect 32-char base64 string
    if not isinstance(b64, str) or len(b64) != 32:
      logger.error("Bad calibration payload from Arduino; expected 32-char base64.")
      return False
    try:
      blob = base64.b64decode(b64.encode("ascii"))
    except Exception:
      logger.exception("Base64 decode failed")
      return False
    if len(blob) != 22:
      logger.error("Decoded calibration size %d != 22 bytes.", len(blob))
      return False
    with open(CAL_BIN, "wb") as f:
      f.write(blob)
    logger.info("Saved calibration to %s", CAL_BIN)
    return True

  def restore_imu_calibration_to_arduino(self):
    """On power up, restore saved calibration into the IMU."""
    try:
      with open(CAL_BIN, "rb") as f:
        blob = f.read()
    except FileNotFoundError:
      logger.info("No calibration file yet; calibrate and save first.")
      return False
    if len(blob) != 22:
      logger.error("Calibration file size %d != 22 bytes.", len(blob))
      return False
    b64 = base64.b64encode(blob).decode("ascii")
    ok = bool(Bridge.call("set_bno_calibration_b64", b64))  # expect True/False
    logger.info("Restore IMU calibration data: %s", "OK" if ok else "FAILED")
    return
  
  def capture_save_and_verify_roundtrip(self):
    # 1) Capture on MCU and get Base64 snapshot
    b64 = Bridge.call("capture_calibration_and_get_b64")
    if not isinstance(b64, str):
      logger.error("Capture failed: MCU did not return a string.")
      return False

    # 2) Decode to raw bytes and sanity-check length
    try:
      blob = base64.b64decode(b64.encode("ascii"))
    except Exception:
      logger.exception("Base64 decode failed")
      return False
    if len(blob) != 22:
      logger.error("Unexpected calibration size %d (wanted 22 bytes).", len(blob))
      return False

    # 3) Save to file (what you already do)
    with open(CAL_BIN, "wb") as f:
      f.write(blob)
    logger.info("Wrote %d bytes to %s", len(blob), CAL_BIN)

    # 4) Send it back to MCU and verify byte-for-byte
    b64_back = base64.b64encode(blob).decode("ascii")
    same = bool(Bridge.call("verify_calibration_b64", b64_back))
    logger.info("MCU byte-for-byte match: %s", "YES" if same else "NO")
    return same
