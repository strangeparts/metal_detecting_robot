"""Heading-bias and cross-track monitoring. Measures only; corrects nothing.

Audit finding #5 (2026-12-01): nothing measures the IMU compass bias at
runtime, so any bias - mounting, motor magnetism, a shop-vs-outdoor
calibration - turns into a permanent sideways offset from the mowing lane.
This module measures that bias and the resulting lane offset and reports
them for the web UI and the logs. Nothing here feeds back into steering or
the heading getters; corrections come later, informed by this data.

Heading bias
------------
While the robot drives straight on an RTK-fixed position, its course over
ground (the direction of the GNSS displacement) is the true direction of
travel. The IMU heading over the same stretch should agree; the difference
is the bias.

Course comes from consecutive positions, not the receiver's headMot: the
sketch's get_gnss_info does not carry headMot / gSpeed, and computing it
here keeps this change out of the sketch. Positions are accumulated from an
anchor until the robot has covered MIN_BASELINE_M; the chord from the anchor
to the newest position is the course, and the circular mean of the IMU
headings over the same samples is what it is compared with. With a ~2 cm
RTK fix a 0.5 m baseline is worth about +-3 degrees per sample, which the
running median then averages down.

The chord is compared with the MEAN heading rather than the last one
because the robot is rarely dead straight: the waypoint controller pursues
a point ~1 m ahead, so it arcs gently, and harder the larger the bias. For
a constant-rate arc sampled evenly in time, the chord direction equals the
heading at mid-time, which is the mean - so gentle arcs measure correctly
and only genuine turns (MAX_YAW_RATE_DPS, MAX_WINDOW_YAW_DEG) are rejected.

Frames. Headings arrive as ENU radians (0 = east, counter-clockwise), from
Sensors.get_imu_heading_enu(), which already includes heading_correction_deg
and the magnetic declination, i.e. it is referenced to TRUE north like the
pymap3d ENU positions the course is computed from. The error is reported in
compass convention (clockwise-positive), the same convention as
heading_correction_deg:

    error = imu_compass - course_compass = course_enu - imu_enu

so a positive error means the IMU reads clockwise of where the robot is
actually going, and heading_correction_deg - bias would cancel it.

Reverse driving (BACKUP, manual backward) is counted with the course
flipped by 180 degrees: the robot points opposite to the way it moves.

Cross-track error
-----------------
The signed perpendicular distance from the robot to the lane line it is
driving: the line through the previous and the current waypoint, positive
to the LEFT of the direction of travel. This is NOT the controller's own
cross_track_error, which is unsigned and measured against the segment ahead
(current -> next waypoint), so it says little about the lane being driven.

Recent RMS / max only count samples on a straight run of the lane (the
current segment collinear with the one before it). Right after a stripe-end
turn the robot is legitimately off the new segment's line, and counting
those samples would bury the steady-state offset this exists to expose.
"""

import collections
import logging
import math
import statistics
import time

logger = logging.getLogger(__name__)

# --- Heading bias ------------------------------------------------------------

# Distance the robot must cover before a course sample is taken (m).
MIN_BASELINE_M = 0.5
# Below this average speed over a window the robot counts as "slow" (m/s).
# Also bounds the window: one that has not reached MIN_BASELINE_M after
# MIN_BASELINE_M / MIN_SPEED_MPS seconds is abandoned.
MIN_SPEED_MPS = 0.08
# Tick-to-tick heading change faster than this is a turn (deg/s). The waypoint
# controller turns at up to max_angular_velocity (0.4 rad/s, ~23 deg/s).
MAX_YAW_RATE_DPS = 8.0
# Largest deviation of any heading in a window from the window's mean (deg).
# Generous on purpose: see the module docstring on arcs.
MAX_WINDOW_YAW_DEG = 10.0
# A new window reports "ok" once it has run this long at speed (s).
SETTLE_S = 1.0
# Positions further apart in time than this do not share a window (s). The
# state machine samples at 5 Hz, and at 1 Hz while a driver runs.
MAX_SAMPLE_GAP_S = 2.5
# GNSS quality gate: RTK fixed (carrier solution 2) and a small 1-sigma
# horizontal accuracy (m). RTK float's tens of centimetres would be worth
# tens of degrees over a half-metre baseline.
REQUIRED_CARRIER_SOLUTION = 2
MAX_HORIZONTAL_ACC_M = 0.05
# Course samples the running median is taken over.
BIAS_WINDOW_N = 30

# --- Cross-track -------------------------------------------------------------

# Recent statistics are over this much history (s).
CROSS_TRACK_WINDOW_S = 30.0
# A cross-track value older than this is no longer current (s): navigation
# only runs on driver-idle ticks, so the value goes stale during a search.
CROSS_TRACK_STALE_S = 1.0
# Consecutive segments within this angle of each other are the same lane (deg).
LANE_COLLINEAR_DEG = 5.0

# --- Logging -----------------------------------------------------------------

SUMMARY_INTERVAL_S = 10.0


def wrap_deg(a):
  """Wrap an angle in degrees to (-180, 180]."""
  a = math.fmod(a, 360.0)
  if a > 180.0:
    a -= 360.0
  elif a <= -180.0:
    a += 360.0
  return a


def circular_mean_rad(angles):
  """Mean direction of angles in radians, in (-pi, pi]."""
  s = sum(math.sin(a) for a in angles)
  c = sum(math.cos(a) for a in angles)
  return math.atan2(s, c)


def circular_median_deg(values):
  """Median of angles in degrees that tolerates the +-180 seam.

  Values are re-expressed as offsets from their circular mean, so a set
  clustered around 180 (say 179 and -179) is not averaged to 0.
  """
  ref = math.degrees(circular_mean_rad([math.radians(v) for v in values]))
  offsets = [wrap_deg(v - ref) for v in values]
  return wrap_deg(ref + statistics.median(offsets))


def enu_rad_to_compass_deg(a):
  """ENU radians (0 = east, CCW) to a compass bearing in [0, 360) (0 = north, CW)."""
  return (90.0 - math.degrees(a)) % 360.0


class HeadingBiasEstimator:
  """Compares IMU heading with GNSS course over ground on straight drives."""

  def __init__(self, time_fn=time.monotonic, window_n=BIAS_WINDOW_N):
    self._time = time_fn
    self._errors = collections.deque(maxlen=window_n)
    self.total_samples = 0
    self.status = "no data"
    self.last_error_deg = None
    self.last_course_deg = None
    self.last_sample_t = None
    self.heading_correction_deg = None
    # Samples accepted since the last periodic log line, as (error, course).
    self.recent = []
    self._window = []  # [(t, x, y, heading_enu_rad)] since the anchor
    self._mode = None
    self._frame_key = None

  def reset(self):
    """Drop every sample: the heading frame they were measured in is gone."""
    self._errors.clear()
    self._window = []
    self.recent = []
    self.total_samples = 0
    self.last_error_deg = None
    self.last_course_deg = None
    self.last_sample_t = None

  def update(self, x, y, heading_enu_rad, gnss_data, direction, mode=None,
             frame_key=None, heading_correction_deg=None):
    """Feed one pose. Returns the new course-sample error (deg), or None.

    Args:
      x, y: ENU position (m).
      heading_enu_rad: IMU heading, ENU radians, as from get_imu_heading_enu().
      gnss_data: the parsed get_gnss_info payload ("carr", "acc").
      direction: +1 driving forward, -1 driving in reverse, None when the
        robot is not in a straight-driving state.
      mode: anything hashable naming what is driving; a change starts a new
        window so one course never spans two maneuvers.
      frame_key: anything hashable that changes when the heading reference
        does (correction, declination). A change resets the
        estimate - errors measured in the old frame are no longer the bias.
      heading_correction_deg: the current mounting correction, used only to
        report what correction would cancel the measured bias.
    """
    t = self._time()
    if frame_key != self._frame_key:
      if self._frame_key is not None:
        logger.info("Heading reference changed - resetting the heading-bias estimate")
      self.reset()
      self._frame_key = frame_key
    self.heading_correction_deg = heading_correction_deg

    if direction is None:
      return self._abandon("not driving straight")
    if x is None or y is None or heading_enu_rad is None:
      return self._abandon("no pose")
    gate = self._gnss_gate(gnss_data or {})
    if gate is not None:
      return self._abandon(gate)

    sample = (t, float(x), float(y), float(heading_enu_rad))
    if (direction, mode) != self._mode:
      self._mode = (direction, mode)
      return self._restart(sample, "collecting")
    if not self._window:
      return self._restart(sample, "collecting")

    prev = self._window[-1]
    dt = t - prev[0]
    if dt <= 0.0:
      return None
    if dt > MAX_SAMPLE_GAP_S:
      return self._restart(sample, "collecting")
    yaw_rate = abs(math.degrees(_wrap_rad(sample[3] - prev[3]))) / dt
    if yaw_rate > MAX_YAW_RATE_DPS:
      logger.debug("Heading bias: turning at %.1f deg/s - window dropped", yaw_rate)
      return self._restart(sample, "turning")

    self._window.append(sample)
    mean_heading = circular_mean_rad([s[3] for s in self._window])
    spread = max(abs(math.degrees(_wrap_rad(s[3] - mean_heading))) for s in self._window)
    if spread > MAX_WINDOW_YAW_DEG:
      logger.debug("Heading bias: %.1f deg of yaw in the window - dropped", spread)
      return self._restart(sample, "turning")

    anchor = self._window[0]
    dx = sample[1] - anchor[1]
    dy = sample[2] - anchor[2]
    dist = math.hypot(dx, dy)
    elapsed = t - anchor[0]
    if dist < MIN_BASELINE_M:
      if elapsed > MIN_BASELINE_M / MIN_SPEED_MPS:
        return self._restart(sample, "slow")
      # A restart's reason stands until the robot has shown it is moving
      # straight again; otherwise a parked robot, or one on a steady slow
      # turn, would flicker to "ok" every time its window restarted. "slow"
      # clears once the window is up to speed; "turning" only when a window
      # completes without tripping a yaw gate.
      if (self.status != "turning" and elapsed >= SETTLE_S
          and dist / elapsed >= MIN_SPEED_MPS):
        self.status = "ok"
      return None
    if dist / elapsed < MIN_SPEED_MPS:
      return self._restart(sample, "slow")

    course_enu = math.atan2(dy, dx)
    if direction < 0:
      course_enu += math.pi
    error = wrap_deg(math.degrees(course_enu - mean_heading))
    course_compass = enu_rad_to_compass_deg(course_enu)
    self._errors.append(error)
    self.recent.append((error, course_compass))
    self.total_samples += 1
    self.last_error_deg = error
    self.last_course_deg = course_compass
    self.last_sample_t = t
    logger.debug("Heading bias sample: error %+.1f deg, course %.1f deg, %.2f m in %.1f s, "
                 "direction %+d", error, course_compass, dist, elapsed, direction)
    # The newest position anchors the next window, so samples do not overlap.
    self._window = [sample]
    self.status = "ok"
    return error

  def _gnss_gate(self, gnss_data):
    carr = gnss_data.get("carr")
    acc = gnss_data.get("acc")
    if carr != REQUIRED_CARRIER_SOLUTION:
      return "RTK float" if carr == 1 else "no RTK"
    if acc is None or acc > MAX_HORIZONTAL_ACC_M:
      return "accuracy too low" if acc is None else f"accuracy {acc * 100:.0f} cm"
    return None

  def _abandon(self, reason):
    self._window = []
    self._mode = None
    self.status = reason
    return None

  def _restart(self, sample, reason):
    self._window = [sample]
    self.status = reason
    return None

  @property
  def bias_deg(self):
    """Running median of the course errors, or None before any sample."""
    if not self._errors:
      return None
    return circular_median_deg(list(self._errors))

  @property
  def spread_deg(self):
    """Median absolute deviation of the errors from the bias (deg)."""
    bias = self.bias_deg
    if bias is None:
      return None
    return statistics.median(abs(wrap_deg(e - bias)) for e in self._errors)

  @property
  def window_count(self):
    return len(self._errors)

  def status_fields(self):
    bias = self.bias_deg
    implied = None
    if bias is not None and self.heading_correction_deg is not None:
      implied = wrap_deg(self.heading_correction_deg - bias)
    return {
      "hb_valid": self.status == "ok",
      "hb_status": self.status,
      "hb_bias_deg": bias,
      "hb_spread_deg": self.spread_deg,
      "hb_window_n": self.window_count,
      "hb_total_n": self.total_samples,
      "hb_last_error_deg": self.last_error_deg,
      "hb_last_course_deg": self.last_course_deg,
      "hb_last_age_s": (self._time() - self.last_sample_t
                        if self.last_sample_t is not None else None),
      "hb_implied_correction_deg": implied,
    }


class CrossTrackMonitor:
  """Signed lateral distance from the lane line, and its recent statistics."""

  def __init__(self, time_fn=time.monotonic, window_s=CROSS_TRACK_WINDOW_S):
    self._time = time_fn
    self.window_s = window_s
    self._samples = collections.deque()  # (t, xte) of on-lane samples
    self.current_m = None
    self.on_lane = False
    self._current_t = None
    self._status = "not navigating"
    self.recent_count = 0  # on-lane samples since the last periodic log line

  def update(self, x, y, path, waypoint_index):
    """Record the cross-track error for the robot at (x, y).

    path is the waypoint list the controller follows and waypoint_index the
    controller's current (target) index. Returns the signed error (m), or
    None when there is no lane line to measure against.
    """
    t = self._time()
    if path is None or len(path) < 2 or waypoint_index is None:
      return self._invalid("no path", t)
    if waypoint_index <= 0:
      return self._invalid("heading to first waypoint", t)
    if waypoint_index >= len(path):
      return self._invalid("path complete", t)
    a = path[waypoint_index - 1]
    b = path[waypoint_index]
    xte = signed_cross_track(x, y, a, b)
    if xte is None:
      return self._invalid("degenerate segment", t)

    self.on_lane = waypoint_index >= 2 and _collinear(path[waypoint_index - 2], a, b)
    self.current_m = xte
    self._current_t = t
    self._status = "ok" if self.on_lane else "turning onto lane"
    if self.on_lane:
      self._samples.append((t, xte))
      self.recent_count += 1
    self._prune(t)
    return xte

  def _invalid(self, reason, t):
    self.current_m = None
    # Stamped like a valid sample, so an invalid reason ages out to "not
    # navigating" too instead of staying on the panel after a stop.
    self._current_t = t
    self.on_lane = False
    self._status = reason
    return None

  def _prune(self, now):
    while self._samples and now - self._samples[0][0] > self.window_s:
      self._samples.popleft()

  @property
  def status(self):
    if self._current_t is not None and self._time() - self._current_t > CROSS_TRACK_STALE_S:
      return "not navigating"
    return self._status

  def stats(self):
    """(rms, max_abs, count) over the window, or (None, None, 0)."""
    self._prune(self._time())
    if not self._samples:
      return None, None, 0
    values = [v for _, v in self._samples]
    rms = math.sqrt(sum(v * v for v in values) / len(values))
    return rms, max(abs(v) for v in values), len(values)

  def status_fields(self):
    status = self.status
    rms, max_abs, count = self.stats()
    return {
      "xt_valid": status == "ok",
      "xt_status": status,
      "xt_now_m": self.current_m if status in ("ok", "turning onto lane") else None,
      "xt_rms_m": rms,
      "xt_max_m": max_abs,
      "xt_n": count,
      "xt_window_s": self.window_s,
    }


class TrackMonitor:
  """Both monitors, plus the periodic INFO summary line."""

  def __init__(self, time_fn=time.monotonic):
    self._time = time_fn
    self.heading = HeadingBiasEstimator(time_fn=time_fn)
    self.cross_track = CrossTrackMonitor(time_fn=time_fn)
    self._last_summary_t = None

  def status(self):
    return {**self.heading.status_fields(), **self.cross_track.status_fields()}

  def maybe_log_summary(self):
    """Log one INFO line per SUMMARY_INTERVAL_S if anything was measured.

    Quiet while nothing is: a robot parked in the shop has no RTK and no
    path, and a line every 10 s saying so would only bury the log.
    Returns the line logged, or None.
    """
    now = self._time()
    if self._last_summary_t is None:
      self._last_summary_t = now
      return None
    if now - self._last_summary_t < SUMMARY_INTERVAL_S:
      return None
    self._last_summary_t = now

    hb = self.heading
    xt = self.cross_track
    recent = hb.recent
    hb.recent = []
    xt_recent = xt.recent_count
    xt.recent_count = 0
    if not recent and not xt_recent:
      return None

    parts = []
    if hb.bias_deg is not None:
      text = (f"heading bias {hb.bias_deg:+.1f} deg (MAD {hb.spread_deg:.1f}, "
              f"n={hb.window_count}/{hb.total_samples})")
      if recent:
        median = circular_median_deg([e for e, _ in recent])
        course = math.degrees(circular_mean_rad([math.radians(c) for _, c in recent])) % 360.0
        text += (f", last {SUMMARY_INTERVAL_S:.0f}s: {len(recent)} at course "
                 f"{course:.0f} deg median {median:+.1f}")
      if hb.heading_correction_deg is not None:
        text += (f"; heading_correction_deg {hb.heading_correction_deg:.1f} would be "
                 f"{wrap_deg(hb.heading_correction_deg - hb.bias_deg):.1f}")
      parts.append(text)
    else:
      parts.append(f"heading bias: no samples ({hb.status})")
    rms, max_abs, count = xt.stats()
    if count:
      now_text = f"{xt.current_m:+.3f}" if xt.current_m is not None else "n/a"
      parts.append(f"cross-track now {now_text} m, RMS {rms:.3f} m, max {max_abs:.3f} m "
                   f"over {xt.window_s:.0f}s (n={count})")
    else:
      parts.append(f"cross-track: no lane samples ({xt.status})")
    line = "Track monitor: " + " | ".join(parts)
    logger.info("%s", line)
    return line


def signed_cross_track(x, y, a, b):
  """Signed distance (m) from (x, y) to the line through a -> b; + is left.

  None for a degenerate (zero-length) segment.
  """
  ax, ay = float(a[0]), float(a[1])
  bx, by = float(b[0]), float(b[1])
  sx, sy = bx - ax, by - ay
  length = math.hypot(sx, sy)
  if length < 1e-6:
    return None
  return (sx * (y - ay) - sy * (x - ax)) / length


def _collinear(p0, p1, p2):
  h1 = math.atan2(float(p1[1]) - float(p0[1]), float(p1[0]) - float(p0[0]))
  h2 = math.atan2(float(p2[1]) - float(p1[1]), float(p2[0]) - float(p1[0]))
  return abs(math.degrees(_wrap_rad(h2 - h1))) <= LANE_COLLINEAR_DEG


def _wrap_rad(a):
  return math.atan2(math.sin(a), math.cos(a))
