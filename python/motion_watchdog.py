"""Motion failsafe.

Decides, every control tick, whether the robot is allowed to drive. Nothing
here commands the motors; the state machine asks this object for permission
and stops the wheels itself when permission is withheld.

Why this exists: the VESCs hold whatever RPM setpoint they were last given.
Simply *not* sending a new command does not stop the robot - it keeps driving
at its last commanded speed until the VESC keepalive lapses. So a tick that
cannot compute a trustworthy command has to actively command a stop, and
something has to decide when that is the case. That is this class.

Two tiers of fault, because they need different responses:

  Transient - GNSS problems that routinely self-heal (a dropped PVT packet,
    accuracy degrading under trees for a few seconds). These inhibit
    *autonomous* motion after the condition persists past a per-signal grace
    period, and clear by themselves as soon as the signal recovers. Manual
    jogging is deliberately still allowed: it does not use GPS at all, and
    blocking it would strand the operator with a robot they cannot drive out
    of whatever spot lost them their fix.

  Latched - faults the robot cannot recover from on their own. A wedged
    BNO085 needs a power cycle. DriveLinearDistance's yaw-hold reads IMU yaw
    (linear_k_yaw is 1.0 in config_parameters, so manual forward/backward
    really do fold it into the wheel trim), and so does RotateToYaw in
    heading mode. Manual left/right are the exception: they go through
    start_relative(), which integrates yaw from wheel deltas alone and never
    calls get_yaw(). We latch those off anyway rather than leave the operator
    half a control set - a robot that can only spin in place is not one you
    can drive home, and the conservative choice is the safe one when the
    pose reference is gone. These inhibit *all* motion and stay tripped
    until reset_latch() is called, which the UI's "Clear motion latch"
    button does.

The grace periods are the whole point. Halting on the first late GNSS packet
would make the robot undriveable at 5Hz, where a dropped packet is routine;
halting on none of them is what we have today.
"""

import logging
import time

logger = logging.getLogger(__name__)

# Minimum u-blox NAV-PVT fixType we will drive on. Per the UBX spec: 0=none,
# 1=dead reckoning, 2=2D, 3=3D, 4=GNSS+dead reckoning, 5=time only. We require
# a real 3D fix; 4 also qualifies, 5 does not (it carries no position), which
# is why this is a set membership test and not a >= comparison.
ACCEPTABLE_FIX_TYPES = frozenset((3, 4))

DEFAULTS = {
  # 1/0 rather than True/False: config_parameters is otherwise all
  # numeric, and the UI writes these values straight into number inputs,
  # which cannot render the string "true".
  "failsafe_enabled": 1,
  # No usable pose snapshot for this long -> inhibit autonomy.
  "failsafe_pose_grace_s": 1.0,
  # fixType outside ACCEPTABLE_FIX_TYPES for this long -> inhibit autonomy.
  "failsafe_fix_grace_s": 3.0,
  # Reported horizontal accuracy worse than the limit for this long.
  "failsafe_acc_grace_s": 3.0,
  # Default limit equals the 0.5m default lawnmower stripe spacing. It was
  # 0.30m (a stripe width is the point past which following the path is not
  # meaningfully different from driving at random), but the nearest RTK base
  # is 47km out and the receiver plateaus at ~0.45m DGNSS accuracy, so 0.50m
  # is what lets the bot drive at all until there is a closer base.
  "failsafe_max_pos_err_m": 0.50,
  # The Arduino's own age-of-last-PVT, in ms. At a 5Hz nav rate a healthy
  # value is ~200ms; 1500 means we have missed several in a row.
  "failsafe_gnss_stale_ms": 1500,
  "failsafe_stale_grace_s": 2.0,
}


class MotionWatchdog:

  def __init__(self, config_parameters=None, time_fn=time.monotonic):
    self._time = time_fn
    self._params = dict(DEFAULTS)
    if config_parameters:
      self.set_parameters(config_parameters)
    # signal name -> monotonic timestamp when it first went bad, or None if
    # the signal is currently healthy.
    self._bad_since = {}
    self._tripped = {}
    self._latched_reason = None
    self._last_log_key = None

  def set_parameters(self, cfg):
    """Adopt any failsafe_* keys present in the state machine's config dict."""
    for key in DEFAULTS:
      if key not in cfg or cfg[key] is None or cfg[key] == "":
        continue
      value = cfg[key]
      if key == "failsafe_enabled":
        # set_unified_parameters_callback() pushes every UI value through
        # float() and falls back to the raw value when that raises. So this
        # arrives as 0.0/1.0 from a numeric toggle, but as the *string*
        # "false" from a textual one - and a non-empty string is truthy, so
        # a naive bool() would silently turn the failsafe back on when the
        # operator asked for it off. Fail safe: anything we do not recognise
        # as a disable keeps the failsafe enabled.
        if isinstance(value, str):
          value = value.strip().lower() not in ("false", "0", "no", "off", "")
        else:
          value = bool(value)
      self._params[key] = value

  @property
  def enabled(self):
    return bool(self._params["failsafe_enabled"])

  def _note(self, name, is_bad, grace_s, now):
    """Track how long `name` has been bad; return True once it exceeds grace."""
    if not is_bad:
      self._bad_since[name] = None
      self._tripped[name] = False
      return False
    first = self._bad_since.get(name)
    if first is None:
      first = now
      self._bad_since[name] = first
    tripped = (now - first) >= grace_s
    self._tripped[name] = tripped
    return tripped

  def update(self, pose_valid, gnss_data):
    """Re-evaluate every health signal. Call once per control tick."""
    now = self._time()
    gnss = gnss_data or {}
    p = self._params

    # --- Latched tier -------------------------------------------------
    # These are reported by the Arduino's own health tracking. Note the
    # explicit `is False` / `is True`: a missing key means "the Arduino did
    # not tell us", which must not read as a fault, or a single malformed
    # Bridge response would latch the robot off.
    if gnss.get("do_imu") is False:
      self._latch("IMU never initialised (do_imu=false)")
    elif gnss.get("imu_dead") is True:
      self._latch("IMU wedged and latched off by the Arduino (imu_dead=true)")

    # --- Transient tier -----------------------------------------------
    self._note("pose", not pose_valid, p["failsafe_pose_grace_s"], now)

    # do_gps false is not recoverable either, but it is a GNSS fault: it
    # should not block the operator from manually driving the robot back.
    self._note("gps_off", gnss.get("do_gps") is False, 0.0, now)

    fix_type = gnss.get("fix_t")
    self._note(
      "fix", fix_type is not None and fix_type not in ACCEPTABLE_FIX_TYPES,
      p["failsafe_fix_grace_s"], now)

    acc = gnss.get("acc")
    self._note(
      "accuracy", acc is not None and acc > p["failsafe_max_pos_err_m"],
      p["failsafe_acc_grace_s"], now)

    age = gnss.get("pvt_age_ms")
    self._note(
      "gnss_stale", age is not None and age > p["failsafe_gnss_stale_ms"],
      p["failsafe_stale_grace_s"], now)

    self._log_transitions()

  def _latch(self, reason):
    if self._latched_reason is None:
      self._latched_reason = reason
      logger.error("MOTION LATCHED OFF: %s", reason)

  def reset_latch(self):
    """Clear a latched fault. The operator asserts the hardware is healthy."""
    if self._latched_reason is not None:
      logger.warning("Motion latch cleared by operator (was: %s)", self._latched_reason)
    self._latched_reason = None

  @property
  def motion_allowed(self):
    """False when even a manual jog is unsafe."""
    if not self.enabled:
      return True
    return self._latched_reason is None

  @property
  def autonomy_allowed(self):
    """False when we should not drive a computed path."""
    if not self.enabled:
      return True
    if self._latched_reason is not None:
      return False
    return not any(self._tripped.values())

  @property
  def reason(self):
    if self._latched_reason is not None:
      return self._latched_reason
    active = sorted(name for name, t in self._tripped.items() if t)
    if not active:
      return None
    return "no valid pose" if active == ["pose"] else ", ".join(active)

  def _log_transitions(self):
    """Log only when the fault set changes, so a held fault is not a firehose."""
    key = (self._latched_reason, tuple(sorted(n for n, t in self._tripped.items() if t)))
    if key == self._last_log_key:
      return
    self._last_log_key = key
    if self.autonomy_allowed:
      logger.info("Motion failsafe clear - autonomous driving permitted")
    else:
      logger.warning("Motion failsafe inhibiting autonomy: %s", self.reason)

  def status(self):
    """Snapshot for the web UI."""
    return {
      "failsafe_enabled": self.enabled,
      "motion_allowed": self.motion_allowed,
      "autonomy_allowed": self.autonomy_allowed,
      "failsafe_latched": self._latched_reason is not None,
      "failsafe_reason": self.reason,
      "failsafe_faults": sorted(n for n, t in self._tripped.items() if t),
      # Signals that are bad right now but still inside their grace period,
      # so they are not inhibiting anything yet. A name only reaches
      # failsafe_faults after its grace elapses, by which point autonomy is
      # already inhibited - so without this the UI cannot show a fault
      # developing, which is the one window where the operator can react
      # before the robot stops itself.
      "failsafe_pending": sorted(n for n, since in self._bad_since.items()
                                 if since is not None and not self._tripped.get(n)),
    }
