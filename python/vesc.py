from arduino.app_utils import Bridge
import logging
import math
import time

logger = logging.getLogger(__name__)

# ---- Defaults (module-level) ----
# Wheel speed (m/s) -> "rpm" passed to set_rpm_*, which sends rpm * 15 (pole
# pairs) as ERPM: rpm = A*v + B*v^2. With the VESC speed loop tracking its
# setpoint, this is pure wheel geometry, 60 / (pi * 0.165 m) = 115.75, B = 0.
# Checked 2026-12-02: a 2 m odometry drive measured 1.99 m on tape and the
# encoder speeds matched the commands within ~0.02 m/s. The older fitted
# curve (A 45.32 / 31.32, B 164.94) was calibrated while the VESC speed loop
# overshot its setpoint 2-3x, and asked for about half the speed at low v.
LEFT_CONSTANT_A = 115.75
LEFT_CONSTANT_B = 0.0

RIGHT_CONSTANT_A = 115.75
RIGHT_CONSTANT_B = 0.0


# How far a wheel can plausibly travel between two odometry samples:
# MAX_PLAUSIBLE_WHEEL_SPEED_M_S times the time between them, plus
# ODOMETRY_JUMP_SLACK_M. The drivers top out at linear_v_max (1 m/s on the
# bot), so twice that is generous. A bigger step is a bad tachometer read,
# not motion: the other wheel's VESC answering (see read_tachometer() in the
# sketch), or a VESC that rebooted and restarted its count at zero.
MAX_PLAUSIBLE_WHEEL_SPEED_M_S = 2.0
ODOMETRY_JUMP_SLACK_M = 0.5


def sign(num):
  if num > 0:
    return 1
  elif num < 0:
    return -1
  else:
    return 0


def clamp(x, lo, hi):
  return max(lo, min(hi, x))


def wrap_pi(a):
  """Wrap angle to [-pi, +pi]."""
  return (a + math.pi) % (2.0 * math.pi) - math.pi


# Distinguishes "caller passed no default" from "caller's default is None".
# Without it the two are the same argument, so a caller passing through an
# attribute that is legitimately None - dt_max, whose documented way to
# disable the clamp is None - gets a KeyError instead of its own value back.
_UNSET = object()


def _cfg_float(cfg, key, default=_UNSET):
  """Read float from config dict. If missing and no default given -> KeyError.

  A default of None is a value, not an omission: it comes back as None.
  """
  if key in cfg and cfg[key] is not None:
    return float(cfg[key])
  if default is _UNSET:
    raise KeyError(f"Missing config parameter: {key}")
  return None if default is None else float(default)


class VESCController:
  def __init__(self, wheel_diameter=0.165, tachometer_calibration=90, time_fn=None):
    self.wheel_diameter = wheel_diameter                                          # Diameter in meters of the wheels
    self.tachometer_calibration = tachometer_calibration                          # Represents the amount of ticks in one rotation of the wheel
    self.wheel_circumference = wheel_diameter * math.pi                           # Wheel circumference in meters
    self.tachometer_m_per_tick = self.wheel_circumference / self.tachometer_calibration  # Meters per tick

    self.last_tachometer_left = 0   # Called a tachometer but acts more like an odometer
    self.last_tachometer_right = 0

    self.time_fn = time_fn if time_fn is not None else time.monotonic
    self._last_sample_t = None  # None until the first sample: nothing to compare against

  def distance_travelled_since_last_sample(self):
    '''Returns a tuple of the distance travelled by the wheels since last check

    A step too big to be real motion (see MAX_PLAUSIBLE_WHEEL_SPEED_M_S) is
    reported as 0 for that wheel, and the new reading becomes the baseline.
    The drivers measure a drive as the sum of these steps, so one swapped
    reading would otherwise offset the rest of the drive by meters.
    '''
    new_tacho_reading_left = Bridge.call("getTachometerReadingLeft")   # Returns cached values, updated every loop of sketch
    new_tacho_reading_right = Bridge.call("getTachometerReadingRight")

    now = self.time_fn()
    limit_m = None
    if self._last_sample_t is not None:
      limit_m = ODOMETRY_JUMP_SLACK_M + MAX_PLAUSIBLE_WHEEL_SPEED_M_S * max(0.0, now - self._last_sample_t)
    self._last_sample_t = now

    distance_travelled_left = self._checked_step(
      "left", (new_tacho_reading_left - self.last_tachometer_left) * self.tachometer_m_per_tick, limit_m)
    distance_travelled_right = self._checked_step(
      "right", (new_tacho_reading_right - self.last_tachometer_right) * self.tachometer_m_per_tick, limit_m)

    self.last_tachometer_left = new_tacho_reading_left
    self.last_tachometer_right = new_tacho_reading_right

    return distance_travelled_left, distance_travelled_right

  @staticmethod
  def _checked_step(wheel, step_m, limit_m):
    """`step_m`, or 0.0 when it is more than a wheel could have moved."""
    if limit_m is None or abs(step_m) <= limit_m:
      return step_m
    logger.warning("Ignoring an impossible %s-wheel odometry step of %+.2f m (limit %.2f m): "
                   "bad tachometer read (wrong VESC answered, or a VESC reset its count)",
                   wheel, step_m, limit_m)
    return 0.0

  def set_speed_m_per_s(self, speed_left, speed_right):
    desired_rpm = sign(speed_left) * ((LEFT_CONSTANT_A * abs(speed_left)) + (LEFT_CONSTANT_B * abs(speed_left)**2))
    self.set_rpm_left(desired_rpm)

    desired_rpm = sign(speed_right) * ((RIGHT_CONSTANT_A * abs(speed_right)) + (RIGHT_CONSTANT_B * abs(speed_right)**2))
    self.set_rpm_right(desired_rpm)

  def set_parameters(self, config_parameters):
    global LEFT_CONSTANT_A, LEFT_CONSTANT_B
    global RIGHT_CONSTANT_A, RIGHT_CONSTANT_B

    # Odometry geometry. Both are UI knobs, so recompute everything derived
    # from them here - the constructor's values are only the seed.
    #
    # Validate before assigning. A zero calibration divides by zero, and a
    # zero diameter is worse because it is silent: tachometer_m_per_tick
    # goes to 0, so the wheels report no travel and every linear move runs
    # to its timeout. Either one raised from here would abort the rest of
    # this method AND the rest of the caller's fan-out - the PID drivers,
    # the watchdog, the heading correction - while the bad value sits in
    # config_parameters and gets written to saved_parameters.json by the
    # UI's separate save message. On the next boot
    # restore_parameters_callback hits the same divide, swallows it, and
    # loses the saved polygon and path with it. Keep the last good
    # geometry instead and say so.
    wheel_diameter = _cfg_float(config_parameters, "wheel_diameter", self.wheel_diameter)
    tachometer_calibration = _cfg_float(
      config_parameters, "tachometer_calibration", self.tachometer_calibration)
    if wheel_diameter > 0 and tachometer_calibration > 0:
      self.wheel_diameter = wheel_diameter
      self.tachometer_calibration = tachometer_calibration
      self.wheel_circumference = self.wheel_diameter * math.pi
      self.tachometer_m_per_tick = self.wheel_circumference / self.tachometer_calibration
    else:
      logger.warning(
        "Ignoring odometry geometry wheel_diameter=%s tachometer_calibration=%s "
        "(both must be > 0); keeping %s / %s",
        wheel_diameter, tachometer_calibration,
        self.wheel_diameter, self.tachometer_calibration)

    LEFT_CONSTANT_A = _cfg_float(config_parameters, "LEFT_CONSTANT_A", LEFT_CONSTANT_A)
    LEFT_CONSTANT_B = _cfg_float(config_parameters, "LEFT_CONSTANT_B", LEFT_CONSTANT_B)

    RIGHT_CONSTANT_A = _cfg_float(config_parameters, "RIGHT_CONSTANT_A", RIGHT_CONSTANT_A)
    RIGHT_CONSTANT_B = _cfg_float(config_parameters, "RIGHT_CONSTANT_B", RIGHT_CONSTANT_B)

  def set_current_left(self, current):
    Bridge.call("setCurrent", current, 55)

  def set_duty_left(self, duty):
    '''Duty is a range from 0 to 1'''
    Bridge.call("setDuty", duty, 55)

  def set_rpm_left(self, rpm):
    Bridge.call("setRPM", rpm * 15, 55)

  def set_current_right(self, current):
    Bridge.call("setCurrent", current, 0)

  def set_duty_right(self, duty):
    '''Duty is a range from 0 to 1'''
    Bridge.call("setDuty", duty, 0)

  def set_rpm_right(self, rpm):
    Bridge.call("setRPM", rpm * 15, 0)

  def stop(self):
    """Stop both wheels by commanding 0 RPM.

    The VESC speed loop actively holds zero, which brakes. The motion
    drivers use this at the end of a move. Do not use it to idle: with no
    load (wheels up on blocks) the speed loop hunts and the motors
    oscillate. Use release() for that.
    """
    self.set_speed_m_per_s(0.0, 0.0)

  def release(self):
    """Let both motors go: zero current, no speed loop holding them."""
    self.set_current_left(0.0)
    self.set_current_right(0.0)


class DriveLinearDistance:
  """
  Drive a differential-drive robot a commanded linear distance using wheel odometry.

  Call start(distance_m) to begin, then update() every loop tick until it
  returns True. dt is computed from wall-clock time between update() calls
  (clamped by dt_max), so the caller doesn't need to run at a fixed frequency.

  PID on average-distance error -> common linear speed, with an optional
  wheel-sync correction (default-off via linear_k_sync=0) that trims left
  vs right from the running L-R odometry mismatch. A stopping-speed cap
  limits the commanded speed as the target is approached.

  Assumptions:
    - `vesc` provides:
      * distance_travelled_since_last_sample() -> (dl_m, dr_m)
      * set_speed_m_per_s(v_left_mps, v_right_mps)
      * stop()
    - Distances are in meters and speeds are in meters/second.
    - `clamp(...)` and `math` exist in the surrounding module.
  """
  def __init__(self, vesc, get_yaw=None, time_fn=None, dt_max=0.05):
    """
    Parameters:
      vesc: Motor/odometry interface for the drivetrain.
      get_yaw (callable|None): returns current yaw in radians. When provided and
        `k_yaw` is non-zero, a PD correction on (initial_yaw - current_yaw) is
        added to the per-wheel trim to actively hold heading during the drive.
      time_fn (callable|None): returns monotonically increasing seconds. Defaults to time.monotonic.
      dt_max (float|None): optional clamp on dt to avoid huge dt after pauses. Set None to disable.
    """
    self.vesc = vesc
    self.get_yaw = get_yaw
    self.time_fn = time_fn if time_fn is not None else time.monotonic
    self.dt_max = dt_max

    self._loop_count = 0
    self._log_every_n = 10
    self._last_update_t = None

    # PID gains (distance error [m] -> speed [m/s])
    self.kp = 1.0
    self.ki = 0.0
    self.kd = 0.05

    # Speed/accel constraints
    self.v_max = 0.6
    self.v_min = 0.0
    self.a_max = 1.0

    # Integral clamp (as speed contribution)
    self.v_i_max = 0.2

    # Deadband to stop (meters)
    self.deadband_abs = 0.02
    self.deadband_pct = 0.02

    # --- NEW: sync correction ---
    self.k_sync = 0.0            # [1/s] : (meters of L-R diff) -> (m/s) correction
    self.max_correction = 0.15   # [m/s] max left/right trim magnitude
    self.sync_deadband = 0.0     # [m] ignore tiny L-R diffs (optional)

    # Yaw-hold correction (IMU-based). Requires get_yaw. Set k_yaw > 0 to enable.
    self.k_yaw = 0.0               # [m/s per rad]     : (yaw error) -> (m/s) trim
    self.kd_yaw = 0.0              # [m/s per (rad/s)] : D term on yaw error
    self.max_yaw_correction = 0.15 # [m/s] max trim magnitude from yaw hold

    # Give up after this long (seconds; 0 disables). A drive that has not
    # reached its deadband by then is stuck: wheels not turning, tachometer
    # frozen, robot against something. Without this, the PID keeps
    # commanding at least v_min for as long as the error stands.
    # Generous on purpose: the tuning actually deployed on the bot is soft
    # enough that a normal short drive takes 5-15 s (see linear_timeout_s
    # in state_machine.config_parameters, which overrides this).
    self.timeout_s = 30.0

    # State
    self.active = False
    self.timed_out = False
    self.target = 0.0
    self.left_traveled = 0.0
    self.right_traveled = 0.0
    self.prev_error = 0.0
    self.i_error = 0.0
    self._target_yaw = None
    self._prev_yaw_error = 0.0
    self._first_yaw_update = True
    self._start_t = None

  def set_parameters(self, cfg):
    # Clamp on the dt fed to the PID. Shared with RotateToYaw: one UI field
    # sets it for both loops.
    self.dt_max = _cfg_float(cfg, "dt_max", self.dt_max)

    self.kp = _cfg_float(cfg, "linear_kp", self.kp)
    self.ki = _cfg_float(cfg, "linear_ki", self.ki)
    self.kd = _cfg_float(cfg, "linear_kd", self.kd)

    self.v_max = _cfg_float(cfg, "linear_v_max", self.v_max)
    self.v_min = _cfg_float(cfg, "linear_v_min", self.v_min)
    self.a_max = _cfg_float(cfg, "linear_a_max", self.a_max)
    self.v_i_max = _cfg_float(cfg, "linear_v_i_max", self.v_i_max)

    self.deadband_abs = _cfg_float(cfg, "linear_deadband_abs", self.deadband_abs)
    self.deadband_pct = _cfg_float(cfg, "linear_deadband_pct", self.deadband_pct)

    self.k_sync = _cfg_float(cfg, "linear_k_sync", self.k_sync)
    self.max_correction = _cfg_float(cfg, "linear_max_correction", self.max_correction)
    self.sync_deadband = _cfg_float(cfg, "linear_sync_deadband", self.sync_deadband)

    self.k_yaw = _cfg_float(cfg, "linear_k_yaw", self.k_yaw)
    self.kd_yaw = _cfg_float(cfg, "linear_kd_yaw", self.kd_yaw)
    self.max_yaw_correction = _cfg_float(cfg, "linear_max_yaw_correction", self.max_yaw_correction)

    self.timeout_s = _cfg_float(cfg, "linear_timeout_s", self.timeout_s)

  def _reset_timing(self):
    self._last_update_t = self.time_fn()

  def start(self, distance_m):
    """
    Begin driving a linear distance (meters). Positive/negative supported.
    """
    if self.active:
      return
    self._loop_count = 0
    self.active = True
    self.timed_out = False
    self.target = float(distance_m)

    self.left_traveled = 0.0
    self.right_traveled = 0.0

    self.prev_error = self.target
    self.i_error = 0.0

    if self.get_yaw is not None:
      self._target_yaw = wrap_pi(self.get_yaw())
    else:
      self._target_yaw = None
    self._prev_yaw_error = 0.0
    self._first_yaw_update = True

    self.vesc.distance_travelled_since_last_sample()
    self._reset_timing()
    self._start_t = self._last_update_t

  def update(self):
    """Call every cycle. Returns True when finished (or inactive).

    Check `timed_out` after a True: a drive that gave up has stopped the
    motors but did not reach its target.
    """
    if not self.active:
      return True

    now = self.time_fn()
    if self._last_update_t is None:
      # Shouldn't normally happen if started correctly, but safe anyway.
      self._last_update_t = now
    if self._start_t is None:
      self._start_t = now

    dt = now - self._last_update_t
    self._last_update_t = now

    # Guard dt for numerical stability
    if dt <= 1e-6:
      dt = 1e-6
    if self.dt_max is not None and dt > self.dt_max:
      dt = self.dt_max

    dl, dr = self.vesc.distance_travelled_since_last_sample()
    self.left_traveled += dl
    self.right_traveled += dr

    avg_traveled = 0.5 * (self.left_traveled + self.right_traveled)
    error = self.target - avg_traveled

    # Finish based on average distance only
    db = max(self.deadband_abs, abs(self.target) * self.deadband_pct)
    if abs(error) <= db:
      logger.info("DONE: target=%+.3f avg=%+.3f err=%+.3f", self.target, avg_traveled, error)
      self.vesc.stop()
      self.active = False
      return True

    if self.timeout_s > 0.0 and (now - self._start_t) > self.timeout_s:
      logger.error("TIMEOUT after %.1fs: target=%+.3f avg=%+.3f err=%+.3f - stopping",
                   now - self._start_t, self.target, avg_traveled, error)
      self.vesc.stop()
      self.active = False
      self.timed_out = True
      return True

    # PID on average error -> base speed
    d_error = (error - self.prev_error) / dt
    self.prev_error = error

    p_contrib = self.kp * error
    d_contrib = self.kd * d_error
    v_no_i = p_contrib + d_contrib

    i_contrib = 0.0
    if self.ki != 0.0:
      self.i_error += error * dt
      i_contrib = clamp(self.ki * self.i_error, -self.v_i_max, self.v_i_max)
      self.i_error = i_contrib / self.ki

    v_pid = v_no_i + i_contrib

    # Stopping-speed cap based on average remaining distance
    v_cap = math.sqrt(max(0.0, 2.0 * self.a_max * abs(error)))

    v_cmd = clamp(v_pid, -self.v_max, self.v_max)
    v_cmd = clamp(v_cmd, -v_cap, v_cap)

    # Minimum speed to keep moving
    if self.v_min > 0.0 and abs(v_cmd) < self.v_min:
      v_cmd = math.copysign(self.v_min, v_cmd)

    # Straightness correction from L-R odometry mismatch (left ahead => slow left, speed right)
    corr = 0.0
    if self.k_sync != 0.0 and self.max_correction > 0.0:
      diff = self.left_traveled - self.right_traveled  # + => left ahead
      if abs(diff) < self.sync_deadband:
        diff = 0.0
      corr = clamp(self.k_sync * diff, -self.max_correction, self.max_correction)

    # Yaw-hold correction (IMU). + yaw_error => need CCW => v_r > v_l => yaw_corr > 0.
    # Always compute yaw_error when we have a heading source so it shows up in
    # the log (useful for baseline drift measurement with k_yaw == 0).
    yaw_corr = 0.0
    yaw_error = 0.0
    if self.get_yaw is not None and self._target_yaw is not None:
      yaw_error = wrap_pi(self._target_yaw - wrap_pi(self.get_yaw()))
      if self._first_yaw_update:
        # Avoid a d_yaw_error spike on the first tick from the seeded 0.0.
        d_yaw_error = 0.0
        self._first_yaw_update = False
      else:
        d_yaw_error = (yaw_error - self._prev_yaw_error) / dt
      self._prev_yaw_error = yaw_error
      if self.k_yaw != 0.0 and self.max_yaw_correction > 0.0:
        yaw_corr = clamp(
          self.k_yaw * yaw_error + self.kd_yaw * d_yaw_error,
          -self.max_yaw_correction, self.max_yaw_correction,
        )

    # Cap each wheel speed
    corr_total = corr + yaw_corr
    v_l = clamp(v_cmd - corr_total, -self.v_max, self.v_max)
    v_r = clamp(v_cmd + corr_total, -self.v_max, self.v_max)

    # Logging
    self._loop_count += 1
    if self._loop_count % self._log_every_n == 0:
      logger.debug(
        "dt=%.3fs dl=%+.4f dr=%+.4f avg=%+.3f err=%+.3f "
        "v_cmd=%+.2f corr=%+.2f yaw_err=%+.3f yaw_corr=%+.2f "
        "vL=%+.2f vR=%+.2f (p=%+.2f i=%+.2f d=%+.2f)",
        dt, dl, dr, avg_traveled, error,
        v_cmd, corr, yaw_error, yaw_corr,
        v_l, v_r, p_contrib, i_contrib, d_contrib,
      )

    self.vesc.set_speed_m_per_s(v_l, v_r)
    return False


class RotateToYaw:
  """
  Rotate a differential-drive robot in place to a desired yaw.

  Call start_relative(delta_yaw_rad) or start_heading(target_yaw_rad), then
  update() every loop tick until it returns True. dt is computed from wall-
  clock time between update() calls (clamped by dt_max), so the caller
  doesn't need to run at a fixed frequency.

  PID on yaw error produces an angular-rate command (capped by w_max and a
  stopping-rate cap), which is translated to per-wheel linear speeds via
  the track width.

  Assumptions:
    - `vesc` provides:
      * distance_travelled_since_last_sample() -> (dl_m, dr_m)
      * set_speed_m_per_s(v_left_mps, v_right_mps)
      * stop()
    - `wrap_pi(...)`, `clamp(...)`, and `math` exist in the surrounding module.
  """
  def __init__(self, vesc, track_width_m, get_yaw=None, time_fn=None, dt_max=0.05):
    """
    Parameters:
      vesc: drivetrain interface (see class docstring).
      track_width_m (float): effective track width (m).
      get_yaw (callable|None): required for start_heading().
      time_fn (callable|None): returns monotonically increasing seconds. Defaults to time.monotonic.
      dt_max (float|None): optional clamp on dt to avoid huge dt after pauses. Set None to disable.
    """
    self.vesc = vesc
    self.track_width_m = float(track_width_m)
    self.get_yaw = get_yaw

    self.time_fn = time_fn if time_fn is not None else time.monotonic
    self.dt_max = dt_max

    self._loop_count = 0
    self._log_every_n = 10
    self._last_update_t = None

    # PID gains (yaw error [rad] -> angular rate [rad/s])
    self.kp = 3.0
    self.ki = 0.0
    self.kd = 0.15

    # Rate/accel constraints
    self.w_max = 2.0
    self.w_min = 0.0      # set >0 only if you must overcome stiction
    self.alpha_max = 8.0  # used for stopping-rate cap

    # Integral clamp (as rate contribution)
    self.w_i_max = 0.6

    # Deadband (radians)
    self.deadband_abs = math.radians(2.0)
    self.deadband_pct = 0.01

    # Give up after this long (seconds; 0 disables). The case this catches
    # is heading mode on a frozen IMU reading: the error never closes, so
    # without a timeout the robot spins at up to w_max until E-STOP.
    # Generous on purpose: with the rotation gains actually deployed on the
    # bot a routine small waggle takes several seconds (see rot_timeout_s
    # in state_machine.config_parameters, which overrides this).
    self.timeout_s = 30.0

    # State
    self.active = False
    self.timed_out = False
    self.mode = None
    self.target = 0.0
    self.yaw_est = 0.0
    self.prev_error = 0.0
    self.i_error = 0.0
    self._start_t = None

  def set_parameters(self, cfg):
    # Same clamp, same UI field as DriveLinearDistance.
    self.dt_max = _cfg_float(cfg, "dt_max", self.dt_max)

    self.kp = _cfg_float(cfg, "rot_kp", self.kp)
    self.ki = _cfg_float(cfg, "rot_ki", self.ki)
    self.kd = _cfg_float(cfg, "rot_kd", self.kd)

    self.w_max = _cfg_float(cfg, "rot_w_max", self.w_max)
    self.w_min = _cfg_float(cfg, "rot_w_min", self.w_min)
    self.alpha_max = _cfg_float(cfg, "rot_alpha_max", self.alpha_max)
    self.w_i_max = _cfg_float(cfg, "rot_w_i_max", self.w_i_max)

    self.deadband_abs = _cfg_float(cfg, "rot_deadband_abs", self.deadband_abs)
    self.deadband_pct = _cfg_float(cfg, "rot_deadband_pct", self.deadband_pct)

    self.timeout_s = _cfg_float(cfg, "rot_timeout_s", self.timeout_s)

    # The same "track_width" knob the waypoint controller reads, so a UI
    # edit moves path following and turns together. Relative turns
    # (MANUAL_LEFT / MANUAL_RIGHT) integrate yaw from wheel odometry, so
    # the width sets how far they actually turn; heading turns close on
    # the IMU and the width only scales the wheel speeds.
    #
    # Validated like the odometry geometry in VESCController.set_parameters,
    # and for the same reason: keep the last good value rather than raise
    # out of the caller's fan-out. Zero divides by zero in update(), and a
    # negative width flips every relative turn into a spin the wrong way.
    #
    # A change applies from the next update(), including mid-turn: the
    # set runs on the socketio thread and update() reads the attribute once
    # per tick. A relative turn's yaw_est is a running sum of per-tick
    # increments, so the angle already accumulated stays as it was measured
    # and only the remaining ticks use the new width. Nothing is rescaled,
    # so yaw_est does not jump; the turn just finishes on the new geometry.
    track_width_m = _cfg_float(cfg, "track_width", self.track_width_m)
    if math.isfinite(track_width_m) and track_width_m > 0:
      if track_width_m != self.track_width_m:
        logger.info("Rotation track width %.3f m -> %.3f m", self.track_width_m, track_width_m)
      self.track_width_m = track_width_m
    else:
      logger.warning("Ignoring track_width=%s (must be finite and > 0); keeping %.3f m",
                     track_width_m, self.track_width_m)

  def _reset_timing(self):
    self._last_update_t = self.time_fn()

  def start_relative(self, delta_yaw_rad):
    """Rotate by a relative angle (rad). Encoder-only yaw estimate."""
    if self.active:
      return
    self._loop_count = 0
    self.active = True
    self.timed_out = False
    self.mode = "relative"
    self.target = float(delta_yaw_rad)
    self.yaw_est = 0.0

    self.prev_error = wrap_pi(self.target)
    self.i_error = 0.0

    self.vesc.distance_travelled_since_last_sample()
    self._reset_timing()
    self._start_t = self._last_update_t

  def start_heading(self, target_yaw_rad):
    """Rotate to an absolute heading (rad). Requires get_yaw()."""
    if self.get_yaw is None:
      raise ValueError("start_heading() requires get_yaw callable (IMU yaw in radians).")
    if self.active:
      return
    self._loop_count = 0
    self.active = True
    self.timed_out = False
    self.mode = "heading"
    self.target = wrap_pi(float(target_yaw_rad))

    self.prev_error = wrap_pi(self.target - wrap_pi(self.get_yaw()))
    self.i_error = 0.0

    self.vesc.distance_travelled_since_last_sample()
    self._reset_timing()
    self._start_t = self._last_update_t

  def update(self):
    """Call every cycle. Returns True when finished (or inactive).

    Check `timed_out` after a True: a rotation that gave up has stopped the
    motors but did not reach its target.
    """
    if not self.active:
      return True

    now = self.time_fn()
    if self._last_update_t is None:
      # Shouldn't normally happen if started correctly, but safe anyway.
      self._last_update_t = now
    if self._start_t is None:
      self._start_t = now

    dt = now - self._last_update_t
    self._last_update_t = now

    # Guard dt for numerical stability
    if dt <= 1e-6:
      dt = 1e-6
    if self.dt_max is not None and dt > self.dt_max:
      dt = self.dt_max

    # Read wheel deltas
    dl, dr = self.vesc.distance_travelled_since_last_sample()

    if self.mode == "relative":
      dtheta = (dr - dl) / self.track_width_m
      self.yaw_est += dtheta
      error = wrap_pi(self.target - self.yaw_est)
      # For relative turns, use turn magnitude for pct deadband
      turn_mag = abs(self.target)
    else:
      yaw = wrap_pi(self.get_yaw())
      error = wrap_pi(self.target - yaw)
      # For heading, pct deadband doesn't really make sense vs abs(target), so use abs(error) scale
      turn_mag = abs(error)

    db = max(self.deadband_abs, turn_mag * self.deadband_pct)
    if abs(error) <= db:
      logger.info("DONE: target=%+.3f rad err=%+.3f rad", self.target, error)
      self.vesc.stop()
      self.active = False
      return True

    if self.timeout_s > 0.0 and (now - self._start_t) > self.timeout_s:
      logger.error("TIMEOUT after %.1fs: mode=%s target=%+.3f rad err=%+.3f rad - stopping",
                   now - self._start_t, self.mode, self.target, error)
      self.vesc.stop()
      self.active = False
      self.timed_out = True
      return True

    # PID angular rate
    d_error = (error - self.prev_error) / dt
    self.prev_error = error

    p_contrib = self.kp * error
    d_contrib = self.kd * d_error

    i_contrib = 0.0
    if self.ki != 0.0:
      self.i_error += error * dt
      i_contrib = clamp(self.ki * self.i_error, -self.w_i_max, self.w_i_max)
      self.i_error = i_contrib / self.ki

    w_pid = p_contrib + i_contrib + d_contrib

    # Stopping-rate cap (helps avoid overshoot)
    w_cap = math.sqrt(max(0.0, 2.0 * self.alpha_max * abs(error)))

    w_cmd = clamp(w_pid, -self.w_max, self.w_max)
    w_cmd = clamp(w_cmd, -w_cap, w_cap)

    if self.w_min > 0.0 and abs(w_cmd) < self.w_min:
      w_cmd = math.copysign(self.w_min, w_cmd)

    # Angular rate -> wheel speeds (in-place)
    v_turn = w_cmd * (self.track_width_m * 0.5)
    vL = -v_turn
    vR = +v_turn

    self._loop_count += 1
    if self._loop_count % self._log_every_n == 0:
      logger.debug(
        "dt=%.3fs dl=%+.4f dr=%+.4f err=%+.3f w_cmd=%+.2f "
        "(p=%+.2f i=%+.2f d=%+.2f) vL=%+.2f vR=%+.2f",
        dt, dl, dr, error, w_cmd,
        p_contrib, i_contrib, d_contrib, vL, vR,
      )

    self.vesc.set_speed_m_per_s(vL, vR)
    return False
