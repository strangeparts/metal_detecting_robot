from enum import Enum
from sequential_waypoint_controller import SequentialWaypointParams, SequentialWaypointController
from vesc import DriveLinearDistance, RotateToYaw
from web_server import WebServer
from lawnmower_algorithm import LawnmowerAlgorithm
from motion_watchdog import MotionWatchdog
from audio_stream import AudioStream
from audio_telemetry import AudioTelemetry
from sensors import correction_to_zero
from track_monitor import TrackMonitor
import logging
import logging_setup
import time
import math
import json
import os
import threading
import numpy as np
from time import perf_counter
from contextlib import contextmanager


logger = logging.getLogger(__name__)

STATE_LOOP_PAUSE_TIME = 0.2
REACTIVE_STATE_LOOP_PAUSE_TIME = 0.05
TRACK_WIDTH = 0.583

# Reject polygons whose lawnmower path would exceed this many waypoints. A
# previous incident persisted a polygon that produced ~240k waypoints, which
# pegged the main thread to 100% CPU and starved the socketio heartbeat. A
# normal hand-drawn polygon fits in a few hundred waypoints.
MAX_ESTIMATED_WAYPOINTS = 10000

# Where Save Audio Clip writes its WAVs: python/audio_clips/ on the bot
# (git-ignored). Copy them off with scp for offline analysis.
AUDIO_CLIP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'audio_clips')

# While a driver (backup, waggle, creep, manual jog) is running, the main
# loop skips telemetry so the Bridge is free for the driver's own round-trips.
# A normal segment finishes well inside DRIVER_TELEMETRY_AFTER_S. Past that
# the maneuver is either long (the 1 m backup) or stuck, and either way the
# watchdog needs fresh data, so telemetry is refreshed once per
# DRIVER_TELEMETRY_INTERVAL_S from then on.
DRIVER_TELEMETRY_AFTER_S = 1.5
DRIVER_TELEMETRY_INTERVAL_S = 1.0

# RTCM corrections keep flowing while a driver runs, on a tighter budget
# than the idle tick's default 0.1 s so the driver's own loop stays fast.
# process_queue() always sends at least one queued frame per call, and a
# driver tick runs ~10x a second, which keeps up with the ~6-10 frames a
# second the caster sends. Skipping RTCM on driver ticks instead starved the
# receiver for the whole 2-3 minute search sequence: the F9P drops RTK after
# 60 s without corrections, and the accuracy failsafe then held the robot
# still after every detection until it reconverged.
DRIVER_RTCM_BUDGET_S = 0.04

# Parameters that change the shape of the lawnmower path. Changing one
# regenerates the path, which restarts it from the first waypoint.
PATH_SHAPE_KEYS = frozenset(("spacing_m", "sweep_angle_deg", "waypoint_interval_m"))
# Parameters consumed by SequentialWaypointParams. Changing one updates the
# live controller in place; the path and the waypoint index survive.
CONTROLLER_KEYS = frozenset((
  "waypoint_reach_distance", "max_linear_velocity", "max_angular_velocity",
  "track_width", "cross_track_gain",
))

@contextmanager
def timer(label=""):
  t0 = perf_counter()
  try:
    yield
  finally:
    dt = perf_counter() - t0
    logger.debug("%s %.6fs", label, dt)

@contextmanager
def enforce_duration(seconds: float, *, label: str = "", on_overrun: str = "ignore"):
    """
    Ensure the `with` block lasts at least/exactly `seconds` wall-clock seconds
    by sleeping for the remaining time on exit.

    on_overrun:
      - "ignore": do nothing if block exceeds `seconds`
      - "raise": raise TimeoutError if block exceeds `seconds`
    """
    if seconds < 0:
        raise ValueError("seconds must be >= 0")

    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        remaining = seconds - elapsed

        if remaining > 0:
            time.sleep(remaining)
        elif on_overrun == "raise":
            raise TimeoutError(
                f"{label} block exceeded {seconds:.6f}s (took {elapsed:.6f}s)"
            )

class State(Enum):
  STOPPED = 1  # Idle Mode for us to set boundaries etc (includes debug functionality)
  SETUP = 2  # Post config computation for lawnmower algorithm and whateverelse we changed in State.CONFIG
  SCANNING = 3  # Following the path we defined while waiting for metal detector to sense something
  BACKUP = 4  # Backing up after metal detection
  WAGGLE_LEFT = 5  # Searching for metal object with waggle left
  WAGGLE_RIGHT = 6  # Searching for metal object with waggle right
  WAGGLE_CENTER = 7 # Turn to center self towards heading seen before backup state
  CREEP = 8  # Creep slightly forward
  MANUAL_FORWARD = 9 # Move desired velocity forward for 1s
  MANUAL_BACKWARD = 10 # Move desired velocity backward for 1s
  MANUAL_LEFT = 11 # Move desired velocity left for 1s
  MANUAL_RIGHT = 12 # Move desired velocity right for 1s
  

class Direction(Enum):
  LEFT = 0
  FORWARD = 1 # Represents movement in the forward direction
  RIGHT = 2
  BACKWARD = 3
  CENTER = 4 # Center is rotation to an initial


# The metal-found sequence. Entered from SCANNING on a detection, and by the
# UI's "WAGGLE & CREEP" button straight into WAGGLE_LEFT.
SEARCH_STATES = (
  State.BACKUP, State.WAGGLE_LEFT, State.WAGGLE_RIGHT, State.WAGGLE_CENTER, State.CREEP,
)
# States that run a driver and therefore tick faster.
REACTIVE_STATES = SEARCH_STATES + (
  State.MANUAL_FORWARD, State.MANUAL_BACKWARD, State.MANUAL_LEFT, State.MANUAL_RIGHT,
)

class StateMachine():

  def __init__(self, sensors, vacuum, gps, vesc_controller, audio_monitor, time_fn=time.monotonic):
    self.state = State.STOPPED
    # Monotonic clock for timeouts and cooldowns; injectable so tests can
    # advance it instead of sleeping.
    self._time = time_fn
    self.sensors = sensors
    self.vacuum = vacuum
    self.gps = gps
    self.vesc_controller = vesc_controller
    self.audio_monitor = audio_monitor
    self.linear_driver = DriveLinearDistance(self.vesc_controller, get_yaw=self.sensors.get_imu_heading_enu)
    # TRACK_WIDTH is only the seed. The configured config_parameters
    # ["track_width"] replaces it through rotation_driver.set_parameters():
    # below once the defaults exist, again in restore_parameters_callback
    # with saved_parameters.json, and on every UI apply.
    self.rotation_driver = RotateToYaw(self.vesc_controller, track_width_m=TRACK_WIDTH, get_yaw=self.sensors.get_imu_heading_enu)
    self.path = []

    # Initialize pathfinding controller with default parameters
    # Will be updated when unified parameters are loaded
    self.pathfinding_controller = None

    self.audio_monitor.start()

    # Get altitude once at startup for ENU coordinate system. Tolerate a
    # Bridge timeout here: if the Arduino is hung in setup (e.g. a wedged
    # BNO085 holds begin_I2C), don't crash-loop the Python container -
    # come up with a reasonable default and let the user recover the bot
    # without a full reboot.
    try:
      self.reference_altitude = self.gps.get_altitude()
      logger.info("Reference altitude set to: %.1fm", self.reference_altitude)
    except Exception:
      logger.exception("Failed to read initial altitude; defaulting to 0")
      self.reference_altitude = 0.0
    self.polygon_latlon = []
    self.lawnmower_controller = LawnmowerAlgorithm()  # ENU-only constructor
    
    # Unified configuration parameters.
    #
    # Every key here is a knob the web UI shows, so every key here has to be
    # one something actually reads - heading_tolerance, manual_drive_time and
    # drive_set_current used to sit in this dict and reach nothing. Deleting a
    # key is safe for a robot with an older saved_parameters.json:
    # restore_parameters_callback() does config_parameters.update(saved), so
    # the stale key is merged straight back in and then simply never read -
    # the UI no longer sends it and nothing looks it up.
    self.config_parameters = {
      # Lawnmower algorithm parameters
      "spacing_m": 0.5,       # distance between stripes (m)
      "sweep_angle_deg": 0.0,  # 0° => stripes along x-axis; try 90 for N-S stripes
      "waypoint_interval_m": 1.0,
      
      # Sequential Waypoint Controller parameters
      "waypoint_reach_distance": 0.3,  # Distance to consider waypoint reached (m)
      "max_angular_velocity": 0.4,     # Maximum angular velocity (rad/s)
      "max_linear_velocity": 1.0,      # Maximum linear velocity (m/s)
      "track_width": TRACK_WIDTH,      # Wheel track width (m) - seeded from module constant; UI can tune
      "heading_correction_deg": 0.0,   # IMU mounting correction added to the compass heading (deg, clockwise +); Zero Heading sets and saves it
      # Magnetic declination, east +. The IMU heading is magnetic, the GPS
      # frame is true north. 7.6 is the WMM value at the Dinosaur Park-n-Ride
      # in Golden for 2026-27 (7.5 in Denver), changing about -0.1 deg/year.
      "magnetic_declination_deg": 7.6,
      "cross_track_gain": 1.5,         # Cross-track error correction gain
      
      # System parameters
      "desired_velocity": 0.2,         # Default desired velocity (m/s)
      "audio_threshold": 10000.0,      # Loudness threshold, used in "peak" mode
      # What counts as a detector hit. "beep": the beep's own frequencies
      # stand out (audio_spectrum.beep_line_score), which motor noise does
      # not trigger; compared against beep_threshold_db. "peak": the loudest
      # sample, against audio_threshold (what the bot did before; motor
      # noise is louder than the beep, so it false-triggers while driving).
      "audio_detection_mode": "beep",
      # Measured 2026-12-09: quiet and motors-only scored at most 4.4 dB,
      # a beep under running motors 9-19 dB, a beep alone ~45 dB.
      "beep_threshold_db": 7.0,
      # Chunks in a row (~125 ms each on the bot) the level must stay above
      # threshold before it counts as a detection. 2 ignores the detector's
      # single-chunk blips: on 2026-12-09 two blips (9.2 and 17.2 dB) each
      # lasted one chunk, while coins held 3+, and a coin beep under
      # running motors held 2-4. Applies in loudness mode and with
      # detect_metals "all"; "non_ferrous" judges whole sounds instead
      # (coin_min_tone_s below).
      "detection_min_chunks": 2,
      # Which targets count, in beep mode: "non_ferrous" ignores the
      # detector's low (iron) tone, so the robot does not stop and vacuum
      # for the buried iron in parking lots; "all" counts both tones.
      # "non_ferrous" judges each whole sound (tone_events.py): mostly high
      # tone is a coin, mostly low tone is iron. Chunk by chunk was not
      # enough: driving over a coin on the ground on 2026-12-09 gave 1-2
      # chunk beeps opening with a brief low tone, and iron sometimes played
      # its high tone for 200 ms right after the low one.
      "detect_metals": "non_ferrous",
      # The "non_ferrous" classifier's settings. Each of lockout 0.75, 1.0
      # and 1.5 s, and gap 0.25 and 0.4 s, got all coins and no iron across
      # the five 2026-12-09 recordings at 16 chunk alignments; a coin tone
      # of 0.13 s let some iron through.
      # - ferrous_lockout_s: a high-tone sound starting this soon after an
      #   iron sound is the iron's. A coin that close after iron is skipped.
      # - ferrous_tone_margin_db: a loud 64 ms frame is high tone when the
      #   high tone beats the low one by more than this.
      # - tone_event_gap_s: quiet a sound may contain before it has ended.
      #   Also the delay before a coin is reported.
      # - coin_min_tone_s / iron_min_tone_s: high tone a coin needs (less is
      #   a blip) and low tone an iron sound needs to start the lockout.
      "ferrous_lockout_s": 1.0,
      "ferrous_tone_margin_db": 0.0,
      "tone_event_gap_s": 0.25,
      "coin_min_tone_s": 0.2,
      "iron_min_tone_s": 0.2,
      # Minimum seconds between a detection starting and ending (and the
      # next starting): AudioMonitor min_event_interval.
      "detection_debounce_s": 0.2,
      
      # Waggle and creep parameters
      "waggle_amplitude_deg": 10.0,       # Yaw oscillation amplitude (degrees)
      "max_waggle_count": 3,              # How many times to wiggle before giving up (no units :3)
      "creep_distance_m": 0.1,          # Distance for each creep movement (m)
      "backup_distance_m": -1,         # Roughly how far the robot backs up in the BACKUP state
      # After a search sequence ends, ignore the metal detector for this
      # long. At the 0.2 m/s desired_velocity, 5 s carries the robot about
      # a metre clear of a target it could not lift, so it does not spend
      # the rest of the scan re-searching the same coin. 0 disables and
      # re-searches it as soon as the coil crosses it again.
      "detection_cooldown_s": 5.0,

      # Google API
      "google_maps_api_key": "",       # API key for google maps

      # Pid Driver Parameters
      "dt_max": 0.25,
      "wheel_diameter": 0.165,
      "tachometer_calibration": 90,
      # Wheel geometry, see the module constants in vesc.py.
      "LEFT_CONSTANT_A": 115.75,
      "LEFT_CONSTANT_B": 0.0,
      "RIGHT_CONSTANT_A": 115.75,
      "RIGHT_CONSTANT_B": 0.0,

      # Linear Driver Variables
      "linear_kp": 1.2,
      "linear_ki": 0.1,
      "linear_kd": 0.05,
      "linear_v_max": 0.7,
      "linear_v_min": 0.4,
      "linear_a_max": 1.0,
      "linear_v_i_max": 0.2,
      "linear_k_sync": 0.0,
      "linear_max_correction": 0.25,
      "linear_sync_deadband": 0.0,
      "linear_k_yaw": 1.0,
      "linear_kd_yaw": 0.0,
      "linear_max_yaw_correction": 0.20,
      "linear_deadband_abs": 0.03,
      "linear_deadband_pct": 0.03,
      # A drive that has not finished in this long is stuck (wheels not
      # turning, tachometer frozen, robot against something). The driver
      # stops itself and the state machine parks in STOPPED.
      #
      # 30 s, not 10: the bot's saved_parameters.json overrides these gains
      # far softer than the code defaults (linear_kp 0.15 against 1.2,
      # linear_a_max 0.05, linear_v_min 0.0) and wins on restore, so a
      # routine 0.4 m backup or 0.5 m manual jog takes 5-15 s. A 10 s
      # timeout would fire during a normal maneuver and park the robot
      # mid-search. This is a backstop for a stuck robot, not a deadline.
      "linear_timeout_s": 30.0,

      # Rotation Driver Variables
      # Floor-tuned 2026-12-02 against the VESC speed loop in
      # tools/vesc/README.md (heading + encoder logs, +-11..80 deg waggles):
      # a 29 deg/s top rate with a 6 deg/s floor keeps the wheels above
      # stick-slip speeds, and no integral term, because at the 10 Hz loop
      # one with rot_kp 2.0 or rot_ki > 0 swung through each target. The
      # deadband has to stay wider than one tick of travel at rot_w_min.
      "rot_kp": 1.0,
      "rot_ki": 0.0,
      "rot_kd": 0.0,
      "rot_w_max": 0.5,
      "rot_w_min": 0.1,
      "rot_alpha_max": 0.5,
      "rot_w_i_max": 0.2,
      "rot_deadband_abs": 0.015,
      "rot_deadband_pct": 0.01,
      # Same idea for rotations. The case this catches is a frozen IMU
      # heading in heading mode: the error never closes, so without a
      # timeout the robot spins at up to w_max until someone hits E-STOP.
      #
      # 30 s for the same reason as linear_timeout_s: on rough ground or
      # with older saved gains a routine 11 degree waggle can take several
      # seconds (the 2026-12-02 tune does one in about 2). A frozen IMU does not need
      # this to be tight anyway - the mid-driver telemetry refresh and the
      # sketch's imu_dead latch catch that case sooner.
      "rot_timeout_s": 30.0,

      "manual_drive_distance": 1,
      "manual_turn_angle": 20,

      # Motion failsafe. See motion_watchdog.py for what each grace period
      # buys; the defaults are tuned for the 5Hz STATE_LOOP_PAUSE_TIME tick.
      "failsafe_enabled": 1,
      "failsafe_pose_grace_s": 1.0,
      "failsafe_fix_grace_s": 3.0,
      "failsafe_acc_grace_s": 3.0,
      "failsafe_max_pos_err_m": 0.50,
      "failsafe_gnss_stale_ms": 1500,
      "failsafe_stale_grace_s": 2.0,
    }

    self.vesc_controller.set_parameters(self.config_parameters)
    self.linear_driver.set_parameters(self.config_parameters)
    self.rotation_driver.set_parameters(self.config_parameters)
    # Without these the code defaults never reach the sensors when there is
    # no save file: restore_parameters_callback returns before its fan-out,
    # which left a fresh install reading magnetic north with declination 0.
    self.sensors.set_heading_correction(self.config_parameters["heading_correction_deg"])
    self.sensors.set_magnetic_declination(self.config_parameters["magnetic_declination_deg"])

    # Decides each tick whether driving is safe. Consulted in run(); nothing
    # else may command the motors past it.
    self.motion_watchdog = MotionWatchdog(self.config_parameters)

    # Heading-bias and cross-track monitoring. Display and logs only: it
    # reads the pose this class already has and steers nothing.
    self.track_monitor = TrackMonitor(time_fn=self._time)
    
    # Parameter persistence
    self.parameters_save_file = "saved_parameters.json"
    # Serializes writes to parameters_save_file. Every writer runs on a web
    # server threadpool thread (Save, a new polygon, Zero Heading), and Zero
    # Heading's read-merge-write would otherwise race a full save and drop
    # one of the two.
    self._save_file_lock = threading.Lock()

    self.web_server = WebServer(set_state_callback=self.set_state_callback,
                                set_unified_parameters_callback=self.set_unified_parameters_callback,
                                on_set_path_polygon=self.set_path_polygon,
                                zero_heading_callback=self.zero_heading_callback,
                                save_parameters_callback=self.save_parameters_callback,
                                sync_client_callback=self.sync_client_callback,
                                clear_motion_latch_callback=self.clear_motion_latch_callback,
                                set_log_level_callback=logging_setup.set_websocket_level,
                                get_log_level_callback=logging_setup.get_websocket_level,
                                audio_listen_callback=self.audio_listen_callback,
                                save_audio_clip_callback=self.save_audio_clip_callback,
                                )
    logging_setup.attach_websocket_handler(self.web_server)
    # Live audio chart in the web UI. Started in run(), not here, so that
    # constructing a StateMachine (the tests do it constantly) spawns no
    # publisher thread.
    self.audio_telemetry = AudioTelemetry(self.audio_monitor, self.web_server, self._audio_status)
    # Raw audio for the web UI's Listen button. Also started in run().
    self.audio_stream = AudioStream(self.audio_monitor, self.web_server)

    # Initialize pathfinding controller with unified parameters
    self.initialize_pathfinding_controller()
    # Detection mode and threshold from the defaults; the restore below
    # applies them again if saved_parameters.json overrides either.
    self._apply_audio_detection()

    # Restore everything (config params + polygon + recomputed path) from
    # saved_parameters.json so startup state matches whatever was last saved.
    self.restore_parameters_callback()
    
    # Metal detection and search state variables
    self.search_start_time = 0
    self.waggle_and_creep_count = 0 # How many times the waggle has been performed so that the robot
    self.waggle_center_heading = 0
    # Monotonic deadline before which _handle_scanning_state ignores the
    # detector. See detection_cooldown_s.
    self._detector_ignored_until = 0.0

    # Driver-run telemetry pacing; see _driver_telemetry_due().
    self._driver_active_since = None
    self._last_driver_telemetry_ts = None

    # Last Arduino-side dead-man trip count seen, so a new trip is logged
    # once rather than every tick. None until the sketch reports one.
    self._last_deadman_trips = None
    self._last_vesc_tacho_wrong = None

    # Latest sensor snapshot, refreshed once per driver-idle loop tick by
    # update_position_tracking() and consumed by _run_navigation_calculations()
    # the same tick, so both functions share a single set of Bridge round-trips.
    # Zeroed until the first tick runs.
    self._last_gnss_data = {}
    # Pose snapshot as (lat, long, heading_enu, x, y), or None when this
    # tick did not produce a usable pose. Deliberately NOT zero-initialised:
    # (0, 0) is the ENU origin and a perfectly valid-looking point, so a
    # zeroed snapshot would have the controller compute a real course from
    # the origin and drive on it after nothing more than a Bridge hiccup.
    self._pose_snapshot = None

    # Tracks how often a fresh GPS fix lands on the Arduino. We detect a
    # new fix by pvt_count (from gnss_info) advancing and record the
    # wall-clock delta in ms so the web UI can show update cadence
    # independent of how often Python polls.
    self._last_pvt_count = None
    self._last_pvt_ts = None
    self._gps_update_interval_ms = None


  def _waypoint_params(self):
    return SequentialWaypointParams(
      waypoint_reach_distance=self.config_parameters["waypoint_reach_distance"],
      max_linear_velocity=self.config_parameters["max_linear_velocity"],
      max_angular_velocity=self.config_parameters["max_angular_velocity"],
      track_width=self.config_parameters["track_width"],
      cross_track_gain=self.config_parameters["cross_track_gain"]
    )

  def initialize_pathfinding_controller(self):
    """Build a fresh pathfinding controller from the current unified parameters.

    This drops any path (and progress along it). Use it at startup; a
    parameter change on a live controller goes through
    set_unified_parameters_callback, which updates params in place.
    """
    waypoint_params = self._waypoint_params()
    self.pathfinding_controller = SequentialWaypointController(waypoint_params)
    logger.info("Initialized pathfinding controller with parameters: %s", waypoint_params)

  def run(self):
    self.web_server.run_threaded()
    self.audio_telemetry.start()
    self.audio_stream.start()
    # Tolerated rather than fatal, like the vacuum clear below: this used to
    # sit outside any guard, so a Bridge that was not answering at startup
    # raised out of main() and left the container exited, with nothing to
    # restart it (2026-12-01). The STOPPED handler releases the motors on
    # the first tick anyway.
    try:
      self.vesc_controller.stop()
    except Exception:
      logger.exception("Could not stop the motors at startup")
    # Clear a vacuum relay that a previous process left energized. The
    # relay is a latched output with no dead-man, so a crash - or the
    # SIGKILL-style exit the SIGTERM handler in main.py replaces - leaves
    # it running, and this fresh Vacuum believes it is off, which makes
    # every ordinary turn_off_vacuum() a no-op including the UI's STOPPED
    # button. Forced, so it drives the relay regardless of that belief.
    # Tolerated rather than fatal for the same reason as the altitude read
    # in __init__: a wedged Arduino must not crash-loop the container.
    try:
      self.vacuum.turn_off_vacuum(force=True)
    except Exception:
      logger.exception("Could not clear the vacuum relay at startup")

    #self.sensors.restore_imu_calibration_to_arduino() # Power up restore calibration if calibration file is present

    try:
      while True:
        self._tick()
    finally:
      # Reached on SystemExit (main.py turns SIGTERM - what
      # `arduino-app-cli app stop` sends - into one), on KeyboardInterrupt,
      # and on anything _guarded_tick does not handle. The VESCs hold their
      # last setpoint and the sketch keeps them alive, so a process that
      # exits mid-drive without this leaves the robot driving.
      self._safe_stop()

  def _loop_time(self):
    # Faster update for reactive states
    if self.state in REACTIVE_STATES:
      return REACTIVE_STATE_LOOP_PAUSE_TIME
    return STATE_LOOP_PAUSE_TIME

  def _tick(self):
    with enforce_duration(self._loop_time()):
      self._guarded_tick()

  def _guarded_tick(self):
    """One control tick that cannot take the process down.

    Every state handler talks to the Arduino over the Bridge, and a Bridge
    timeout raises. Before this guard, an exception anywhere in the tick
    unwound run(), the process died, and the container came back ~20 s
    later - all while the VESCs held their last RPM setpoint, kept alive by
    the sketch's keepalive. Park in STOPPED: a tick that raised does not
    know what it last commanded, and STOPPED's handler re-safes the motors,
    drivers and vacuum on every tick until the operator says otherwise.
    """
    try:
      self._tick_body()
    except Exception:
      logger.exception("Unhandled error in control loop - stopping motors and parking in STOPPED")
      self._safe_stop()
      self.linear_driver.active = False
      self.rotation_driver.active = False
      self.set_state(State.STOPPED)

  def _safe_stop(self):
    """Safe both actuators, and log rather than raise if either fails.

    Separate try blocks on purpose: this is the only safing that runs on
    the SIGTERM exit - there is no next tick for _handle_stopped_state to
    turn the vacuum off on - so a dead Bridge on the motor stop must not
    skip the vacuum. The vacuum call is forced because the process may be
    going away, and a relay left latched survives it (see run()).
    """
    try:
      self.vesc_controller.stop()
    except Exception:
      logger.exception("Could not command a motor stop")
    try:
      self.vacuum.turn_off_vacuum(force=True)
    except Exception:
      logger.exception("Could not turn the vacuum off")

  def _update_watchdog(self):
    self.motion_watchdog.update(
      pose_valid=self._pose_snapshot is not None,
      gnss_data=self._last_gnss_data,
    )

  def _driver_telemetry_due(self):
    """Pace telemetry while a driver is running. See DRIVER_TELEMETRY_AFTER_S."""
    now = self._time()
    if self._driver_active_since is None:
      self._driver_active_since = now
      return False
    if now - self._driver_active_since < DRIVER_TELEMETRY_AFTER_S:
      return False
    last = self._last_driver_telemetry_ts
    if last is not None and now - last < DRIVER_TELEMETRY_INTERVAL_S:
      return False
    self._last_driver_telemetry_ts = now
    return True

  def _tick_body(self):
    if not self.linear_driver.active and not self.rotation_driver.active:
      self._driver_active_since = None
      self._last_driver_telemetry_ts = None
      with timer("process_rtcm_queue"):
        self.gps.process_rtcm_queue()
      # Update position tracking for web interface
      with timer("update_position_tracking"):
        self.update_position_tracking()
      # Send navigation debug updates in all states
      with timer("run_navigation_calculations"):
        self._run_navigation_calculations(state_name=self.state.name.lower())
      # Driver-idle ticks are where fresh sensor data normally comes from.
      # Enforcement below runs every tick regardless, so a fault latched
      # here still bites while a driver is mid-run.
      self._update_watchdog()
    else:
      with timer("driver_process_rtcm_queue"):
        self.gps.process_rtcm_queue(time_budget_s=DRIVER_RTCM_BUDGET_S)
      if self._driver_telemetry_due():
        # A driver has been running long enough that stale telemetry is a
        # liability. Without this a BNO085 that wedged mid-waggle could never
        # latch - the watchdog only saw data on idle ticks, and a waggle on a
        # frozen heading never goes idle - and the UI's robot marker froze for
        # the whole backup/waggle/creep sequence. Navigation is deliberately
        # not recomputed here: nothing in a driver state consumes it.
        with timer("driver_update_position_tracking"):
          self.update_position_tracking()
        self._update_watchdog()

    if not self._enforce_motion_failsafe():
      return

    if self.state == State.STOPPED:
      self._handle_stopped_state()
    elif self.state == State.SETUP:
      self._handle_setup_state()
    elif self.state == State.SCANNING:
      self._handle_scanning_state()
    elif self.state == State.BACKUP:
      self._handle_backup_state()
    elif self.state == State.WAGGLE_LEFT:
      self._handle_waggle_state(Direction.LEFT)
    elif self.state == State.WAGGLE_RIGHT:
      self._handle_waggle_state(Direction.RIGHT)
    elif self.state == State.WAGGLE_CENTER:
      self._handle_waggle_state(Direction.CENTER)
    elif self.state == State.CREEP:
      self._handle_creep_state()
    elif self.state == State.MANUAL_FORWARD:
      self._handle_manual_drive_state(distance=self.config_parameters["manual_drive_distance"])
    elif self.state == State.MANUAL_BACKWARD:
      self._handle_manual_drive_state(distance=-self.config_parameters["manual_drive_distance"])
    elif self.state == State.MANUAL_LEFT:
      self._handle_manual_rotate_state(angle_yaw_degrees=self.config_parameters["manual_turn_angle"])
    elif self.state == State.MANUAL_RIGHT:
      self._handle_manual_rotate_state(angle_yaw_degrees=-self.config_parameters["manual_turn_angle"])

  def _driver_done(self, driver):
    """Step `driver`; True when it finished normally this tick.

    A driver that hit its timeout has already stopped the motors, but the
    caller must not advance to its next state either - the next waggle
    would spin on the same frozen heading. Park in STOPPED instead and
    return False so the caller does nothing further.
    """
    if not driver.update():
      return False
    if driver.timed_out:
      logger.error("%s timed out - parking in STOPPED", type(driver).__name__)
      self.set_state(State.STOPPED)
      return False
    return True

  def _enforce_motion_failsafe(self):
    """Apply the motion failsafe for this tick.

    Returns True if the caller should go on to dispatch its state handler,
    False if this tick has been consumed holding the robot still.
    """
    wd = self.motion_watchdog

    if not wd.motion_allowed:
      # Unrecoverable fault. DriveLinearDistance's yaw-hold and RotateToYaw
      # in heading mode both read IMU yaw; manual left/right go through
      # start_relative() and are encoder-only, so they would technically
      # still be safe. We inhibit them too - half a control set cannot drive
      # the robot home, and see motion_watchdog's module docstring for the
      # full argument. Park in STOPPED and let its handler do the actual
      # safing (motors, drivers, vacuum) on this tick and every later one.
      if self.state != State.STOPPED:
        logger.error("Motion latched off (%s) - forcing STOPPED", wd.reason)
        self.set_state(State.STOPPED)
      return True

    if self.state == State.SCANNING and not wd.autonomy_allowed:
      # A path_complete still has to be acted on while autonomy is inhibited.
      # compute() sets the controller inactive when it emits one, so no later
      # tick can regenerate it: dropping it here would strand the machine in
      # SCANNING forever, with the vacuum still running and the UI showing a
      # scan that has actually finished.
      #
      # Do the completion here rather than delegating to
      # _handle_scanning_state(), which checks the metal detector first and
      # would transition to BACKUP on a hit. BACKUP is not covered by this
      # guard (it only inhibits SCANNING), so that would resume the autonomous
      # backup/waggle/creep sequence on the very tick we decided autonomy is
      # unsafe. Park instead: STOPPED is where a finished path belongs, and
      # its handler safes the motors, drivers and vacuum.
      output = getattr(self, '_last_navigation_output', None)
      if output and output.get('status') == 'path_complete':
        logger.info("Path complete during a transient fault - parking in STOPPED")
        self.vesc_controller.stop()
        self._last_navigation_output = None
        self.set_state(State.STOPPED)
        return False

      # Transient GNSS fault while following the path. Stop actively: the
      # VESCs hold their last RPM setpoint, so declining to send a command
      # is NOT the same as stopping - it would coast on indefinitely at the
      # last commanded speed. Stay in SCANNING rather than transitioning, so
      # path following resumes by itself once the fix recovers.
      self.vesc_controller.stop()
      self._last_navigation_output = None
      return False

    return True

  def _handle_stopped_state(self):
    """Handle the STOPPED state - idle mode with debug functionality"""
    # release(), not stop(): stop() holds 0 RPM on the VESC speed loop every
    # tick, and with no load (wheels up on blocks, 2026-12-01) that hunts and
    # the motors oscillate.
    self.vesc_controller.release()
    self.linear_driver.active = False
    self.rotation_driver.active = False
    self.vacuum.turn_off_vacuum()
    #self.sensors.save_imu_calibration_from_arduino()  # This will try and save calibration but only if the imu is calibrated
    #self.sensors.capture_save_and_verify_roundtrip()

  def _handle_setup_state(self):
    """Handle the SETUP state - post config computation"""
    logger.info("SETUP state: Generating lawnmower path...")

    # Generate the lawnmower path if we have a polygon
    if self.polygon_latlon and len(self.polygon_latlon) >= 3:
      self.update_path()
      logger.info("Generated lawnmower path with %d waypoints", len(self.path))
    else:
      # Park rather than wait here: SETUP has no motor command of its own,
      # and sitting in it re-logged this warning five times a second.
      logger.warning("No valid polygon set. Cannot generate lawnmower path. "
                     "Set a search area polygon, then Start Search again.")
      self.set_state(State.STOPPED)
      return

    # Transition to SCANNING state
    self.set_state(State.SCANNING)

  def _handle_scanning_state(self):
    """Handle the SCANNING state - following path while waiting for metal detector"""
    # Check for metal detection using audio monitor
    if self._time() >= self._detector_ignored_until and self.audio_monitor.is_above():
      logger.info("Metal detected! Transitioning to backup state")
      self.set_state(State.BACKUP)
      return
    
    # Navigation calculations and debug data are handled by main loop
    # We just need to get the latest navigation output for motor commands
    #
    # Every branch below either commands a speed or commands a stop. That is
    # deliberate: the VESCs hold their last RPM setpoint, so a tick that
    # falls through without commanding anything leaves the robot driving at
    # whatever it was last told. This used to be the behaviour on path
    # completion - compute() returns status "path_complete" carrying
    # v_L/v_R of 0.0, but only the "ok" branch existed, so those zeros were
    # never applied and the robot drove on past the end of its path.
    output = getattr(self, '_last_navigation_output', None)
    if not output:
      # No navigation output at all (no active path, or the pose was not
      # trustworthy this tick). Nothing to follow, so hold still.
      self.vesc_controller.stop()
      return

    status = output.get('status')
    if status == 'ok':
      with timer("Setting motor speeds"):
        self.vesc_controller.set_speed_m_per_s(speed_right=output['v_R'], speed_left=output['v_L'])
    elif status == 'path_complete':
      logger.info("Path complete - stopping and returning to STOPPED")
      self.vesc_controller.stop()
      self.set_state(State.STOPPED)
    else:
      logger.warning("Navigation status %r - stopping", status)
      self.vesc_controller.stop()
    
  def _run_navigation_calculations(self, state_name="unknown"):
    """
    Run navigation calculations and return the output.
    
    This function extracts the common navigation logic used by all states.
    It gets sensor data, computes navigation output, and sends debug data to web interface.
    
    Args:
        state_name (str): Name of the calling state for logging purposes
        
    Returns:
        dict or None: Navigation output dictionary if successful, None if no active path
    """
    if not (self.pathfinding_controller and self.pathfinding_controller.is_active):
      #print("No active path - navigation dialog not available")
      # Clear the previous tick's output. The controller goes inactive when
      # the path completes, and leaving the last command here would let
      # _handle_scanning_state() go on acting (or, worse, go on NOT acting -
      # see below) on a command computed for a path that no longer exists.
      self._last_navigation_output = None
      return None

    # Reuse the sensor snapshot taken by update_position_tracking() earlier
    # in this same driver-idle tick (see comment there). Reading the Bridge
    # again here previously starved the Arduino getPVT() loop.
    if self._pose_snapshot is None:
      # update_position_tracking() failed (or hasn't run yet) and swallowed
      # the exception, so we have no pose we can trust. Publish no navigation
      # output rather than steering from a stale or origin-valued one;
      # _handle_scanning_state() skips motor commands when this is falsy.
      logger.warning("No pose snapshot this tick - skipping navigation")
      self._last_navigation_output = None
      return None

    gps_lat, gps_long, heading, x, y = self._pose_snapshot
    heading_deg = math.degrees(heading)

    logger.debug("ENU Position: X=%.3fm, Y=%.3fm", x, y)
    logger.debug("ENU Heading: %.1f° (%.3f rad)", heading_deg, heading)

    # Read the GNSS payload that update_position_tracking() parsed this tick.
    gnss_data = self._last_gnss_data
    rtk_status      = gnss_data.get('fix_t', 0)
    rtk_accuracy    = gnss_data.get('acc')       # meters, may be None
    satellite_count = gnss_data.get('sat_c', 0)
    signal_strength = gnss_data.get('sat_s', 0.0)

    rtk_status_text = self._get_rtk_status_text(rtk_status)
    accuracy_text = f"{rtk_accuracy:.2f}m" if rtk_accuracy is not None else "N/A"
    signal_text = f"{signal_strength:.1f} dBHz" if signal_strength is not None else "N/A"
    logger.debug("GPS Fix Status: %s, Accuracy: %s", rtk_status_text, accuracy_text)
    logger.debug("Satellites: %s, Signal Strength: %s", satellite_count, signal_text)

    v_des = self.config_parameters["desired_velocity"]  # desired velocity from web interface

    # Compute motor speeds
    output = None
    with timer("Computing motor speeds"):
      output = self.pathfinding_controller.compute((x, y, heading), v_des)
    logger.debug("Navigation output (%s state): %s", state_name, output)

    # Store the navigation output for use by state handlers
    self._last_navigation_output = output

    # Only while following the path: the controller stays active (and this
    # keeps running) after STOPPED or during a search, and a parked robot's
    # offset would only dilute the lane statistics.
    if output['status'] == 'ok' and self.state == State.SCANNING:
      self._update_cross_track_monitor(x, y)

    # Send debug data to web interface
    if output['status'] == 'ok':
      self._send_navigation_debug_data(x, y, heading_deg, output, gps_lat, gps_long)
      logger.debug("Navigation dialog updated in %s state", state_name)
    else:
      logger.debug("Navigation status: %s - no debug data sent", output['status'])

    return output

  def _handle_backup_state(self):
    """Handle the BACKUP state - backing up after metal detection"""
    if self.search_start_time == 0:
      logger.info("Starting backup after metal detection")
      self._reset_search_state()
      self.search_start_time = time.time()
      self.vesc_controller.stop()
      self.vacuum.turn_on_vacuum()
      self.linear_driver.start(self.config_parameters["backup_distance_m"])
      self.waggle_center_heading = self.wrap_to_pi(self.sensors.get_imu_heading_enu())

    if self._driver_done(self.linear_driver):
      self.vesc_controller.stop()
      self.search_start_time = 0
      self.set_state(State.WAGGLE_LEFT)

  def _handle_waggle_state(self, direction):
    """Handle waggle states - searching for metal object by rotating left, right, or center."""
    # Perform waggle and movements
    self._waggle_yaw(direction)

  def _handle_creep_state(self):
    """Handle CREEP state, slowly creeps forward a small distance"""

    # Check for search timeout
    if self.waggle_and_creep_count >= self.config_parameters["max_waggle_count"]:
      logger.info("Waggle count max reached, returning to scanning")
      self.vacuum.turn_off_vacuum()
      self._reset_search_state()
      self.waggle_and_creep_count = 0
      cooldown = self.config_parameters["detection_cooldown_s"]
      if cooldown > 0:
        self._detector_ignored_until = self._time() + cooldown
        logger.info("Ignoring the metal detector for %.1fs while driving clear", cooldown)
      self.set_state(State.SCANNING)
      return

    self._creep_tiny()

  def _handle_manual_drive_state(self, distance):
    self.linear_driver.start(distance)
    if self._driver_done(self.linear_driver):
      self.set_state(State.STOPPED)

  def _handle_manual_rotate_state(self, angle_yaw_radians=None, angle_yaw_degrees=None):
    if angle_yaw_radians:
      self.rotation_driver.start_relative(angle_yaw_radians)
    elif angle_yaw_degrees:
      self.rotation_driver.start_relative(math.radians(angle_yaw_degrees))
    else:
      raise ValueError("No angle given")
    if self._driver_done(self.rotation_driver):
      self.set_state(State.STOPPED)

  def wrap_to_pi(self, a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi

  def angle_diff(self, target: float, current: float) -> float:
    """Shortest signed angle from current to target, in (-pi, pi]."""
    return math.atan2(math.sin(target - current), math.cos(target - current))

  def _waggle_yaw(self, direction):
    """Perform yaw waggle movement"""
    
    # Set target yaw: ±amplitude from center
    amplitude_rad = math.radians(self.config_parameters["waggle_amplitude_deg"])
    
    if direction == Direction.LEFT:
      desired_heading = self.wrap_to_pi(self.waggle_center_heading + amplitude_rad)
    elif direction == Direction.RIGHT:
      desired_heading = self.wrap_to_pi(self.waggle_center_heading - amplitude_rad)
    elif direction == Direction.CENTER:
      desired_heading = self.wrap_to_pi(self.waggle_center_heading)
    else:
      # Shouldn't happen
      self.vesc_controller.stop()
      return

    self.rotation_driver.start_heading(desired_heading)

    if not self._driver_done(self.rotation_driver):
      return
    if self.state == State.WAGGLE_LEFT:
      self.set_state(State.WAGGLE_RIGHT)
    elif self.state == State.WAGGLE_RIGHT:
      self.set_state(State.WAGGLE_CENTER)
    elif self.state == State.WAGGLE_CENTER:
      self.set_state(State.CREEP)

  def _creep_tiny(self):
    """Perform tiny creep movements"""
    self.linear_driver.start(self.config_parameters["creep_distance_m"])
    if self._driver_done(self.linear_driver):
      self.vesc_controller.stop()  # Stop linear motion
      self.waggle_and_creep_count += 1
      self.set_state(State.WAGGLE_LEFT)

  def _reset_search_state(self):
    """Reset all search state variables"""
    self.search_start_time = 0
    self.waggle_and_creep_count = 0
    self.vacuum.turn_off_vacuum()

  def _send_navigation_debug_data(self, x, y, heading_deg, output, gps_lat, gps_long):
    """Send navigation debug data to the web interface"""
    # Get ENU origin from sensors (the polygon's lower-left corner)
    enu_origin_lat, enu_origin_lon, enu_origin_alt = self.gps.get_enu_origin()

    # Calculate target angle from robot to current waypoint
    current_waypoint = output.get('current_waypoint')
    if current_waypoint is not None:
      dx = current_waypoint[0] - x
      dy = current_waypoint[1] - y
      target_angle = math.degrees(math.atan2(dy, dx))
    else:
      target_angle = heading_deg

    # Prepare navigation debug data dictionary with proper formatting
    lookahead_point = current_waypoint if current_waypoint is not None else [x, y]
    closest_point = current_waypoint if current_waypoint is not None else [x, y]

    # Pre-compute lat/lng for the overlay markers using the same ellipsoidal
    # projection (pymap3d) the rest of the bot uses. Doing this in Python
    # avoids the JS-side spherical / flat-Earth approximation, whose error
    # scales with distance from the ENU origin (hundreds of meters of offset
    # observed when the polygon was drawn ~50km from the robot's GPS fix).
    lookahead_lat, lookahead_lng, _ = self.gps.xy_to_gps(
      lookahead_point[0], lookahead_point[1], self.reference_altitude
    )
    closest_lat, closest_lng, _ = self.gps.xy_to_gps(
      closest_point[0], closest_point[1], self.reference_altitude
    )

    debug_data = {
      'robot_lat': float(gps_lat),
      'robot_lng': float(gps_long),
      'lookahead_lat': float(lookahead_lat),
      'lookahead_lng': float(lookahead_lng),
      'closest_lat': float(closest_lat),
      'closest_lng': float(closest_lng),
      'robot_heading': float(heading_deg),
      'target_angle': float(target_angle),
      'kappa': 0.0,  # Sequential waypoint doesn't use curvature
      'v_cmd': float(output.get('v_cmd', 0)),
      'omega': float(output.get('omega', 0)),
      'v_L': float(output.get('v_L', 0)),
      'v_R': float(output.get('v_R', 0)),
      'Ld': float(output.get('distance_to_waypoint', 0)),  # Use distance to waypoint as "lookahead"
      'cross_track_error': float(output.get('cross_track_error', 0)),  # Use actual cross-track error in meters
      'turning_radius': None,  # Sequential waypoint doesn't use turning radius
      'path_length': int(self.pathfinding_controller.total_waypoints),
      'total_segments': self.pathfinding_controller.total_segments,
      'path_progress': float(output.get('path_progress', 0.0)),
      'sequential_following': True,  # Always true for sequential waypoint controller
      'current_segment': int(output.get('current_segment', 0)),
      'segment_distance': float(output.get('distance_to_waypoint', float('inf'))) if output.get('distance_to_waypoint', float('inf')) != float('inf') else None,
      'waypoint_reach_distance': float(self.config_parameters["waypoint_reach_distance"]),
      'robot_state': self.state.name  # Add current robot state
    }
    
    # Include ENU origin if provided
    if enu_origin_lat is not None and enu_origin_lon is not None:
      debug_data['enu_origin_lat'] = float(enu_origin_lat)
      debug_data['enu_origin_lon'] = float(enu_origin_lon)
    
    # Include GPS accuracy if we have a fix (from the GNSS payload
    # update_position_tracking parsed this tick).
    gps_accuracy = self._last_gnss_data.get('acc')
    if gps_accuracy is not None:
      debug_data['gps_accuracy'] = float(gps_accuracy)
    
    self.web_server.show_navigation_debug(debug_data)

  def set_state_callback(self, state):
    """Operator-initiated state change from the web UI (runs on the socketio thread)."""
    try:
      new_state = State[state]
    except KeyError:
      logger.warning("Ignoring unknown robot state %r from the web UI", state)
      return
    logger.info("Set state to: %s", new_state.name)

    # A click is a fresh start, so abort whatever driver is mid-run. Without
    # this, BACKUP clicked during a manual drive inherits the manual drive's
    # target (start() is a no-op while active) and "finishes" the backup by
    # completing the manual drive instead. The main loop's next tick sees
    # the inactive driver and the new state's handler starts clean.
    self.linear_driver.active = False
    self.rotation_driver.active = False
    if new_state == State.BACKUP:
      self.search_start_time = 0

    if new_state == State.WAGGLE_LEFT and self.state not in SEARCH_STATES:
      # The UI's "WAGGLE & CREEP" button enters the sequence without going
      # through BACKUP, which is where the waggle centre is normally
      # captured. Without this the robot waggles around whatever heading the
      # previous search left here - ENU east on a fresh boot.
      try:
        self.waggle_center_heading = self.wrap_to_pi(self.sensors.get_imu_heading_enu())
      except Exception:
        logger.exception("Could not read the heading for the waggle centre; keeping the previous one")

    self.set_state(new_state)

  def _get_rtk_status_text(self, rtk_status):
    """Convert a UBX-NAV-PVT fixType code to human-readable text.

    These are fixType values (the sketch reports gnss.getFixType() as
    "fix_t"), NOT carrier-solution values. 4 and 5 used to be labelled
    "RTK Fixed" / "RTK Float", which are getCarrierSolutionType() codes -
    so the UI would claim an RTK fix whenever the receiver reported a
    combined GNSS/dead-reckoning solution. RTK quality is reported
    separately as "carr" (0 none, 1 float, 2 fixed) and "diff" (whether
    corrections are being applied) since #84; see rtk_carrier /
    rtk_diff_soln in the position payload. The motion failsafe judges fix
    quality by the reported horizontal accuracy, not by either of these.
    """
    status_map = {
      0: 'No Fix',
      1: 'Dead Reckoning',
      2: '2D Fix',
      3: '3D Fix',
      4: 'GNSS + Dead Reckoning',
      5: 'Time Only'
    }
    return status_map.get(rtk_status, 'Unknown')

  def set_unified_parameters_callback(self, data):
    """Apply a parameter payload from the web UI (runs on the socketio thread).

    The UI sends every field on every "Apply All Parameters", so this diffs
    against the current values and fans out only what actually changed.
    That matters most for the path: regenerating it resets the waypoint
    index, and before this diff any Apply mid-scan - bumping
    desired_velocity, say - sent the robot back to the first waypoint.
    """
    changed = set()
    for name in self.config_parameters:
      if name not in data or data[name] is None or data[name] == "":
        continue
      raw = data[name]
      try:
        value = float(raw)
      except (TypeError, ValueError):
        value = raw
      old = self.config_parameters[name]
      if value == old:
        continue
      self.config_parameters[name] = value
      changed.add(name)
      logger.info("Updated %s: %s -> %s", name, old, value)

    if not changed:
      logger.info("Parameters applied: nothing changed")
      return

    if changed & {"audio_threshold", "audio_detection_mode", "beep_threshold_db",
                  "detection_min_chunks", "detect_metals", "ferrous_lockout_s",
                  "ferrous_tone_margin_db", "detection_debounce_s", "tone_event_gap_s",
                  "coin_min_tone_s", "iron_min_tone_s"}:
      self._apply_audio_detection()
    self.vesc_controller.set_parameters(self.config_parameters)
    self.linear_driver.set_parameters(self.config_parameters)
    self.rotation_driver.set_parameters(self.config_parameters)
    self.motion_watchdog.set_parameters(self.config_parameters)
    # From #94. Lives with the other fan-outs rather than behind a
    # `"heading_correction_deg" in changed` guard, for the same reason
    # they do: it is an idempotent assignment, and keeping the set
    # together means a new parameter cannot be half-wired.
    self.sensors.set_heading_correction(self.config_parameters["heading_correction_deg"])
    self.sensors.set_magnetic_declination(self.config_parameters["magnetic_declination_deg"])

    if changed & CONTROLLER_KEYS:
      # Swap the params on the live controller. Rebuilding it would drop
      # the path, and the waypoint index with it.
      self.pathfinding_controller.params = self._waypoint_params()
      logger.info("Updated pathfinding controller parameters in place: %s",
                  self.pathfinding_controller.params)
    if changed & PATH_SHAPE_KEYS:
      if self.state == State.SCANNING:
        logger.warning("Path shape changed mid-scan - regenerating; the scan restarts from the first waypoint")
      self.update_path()

  def update_path(self):
    logger.info("update_path() called - starting path generation...")

    # Check if we have a valid polygon
    if not self.polygon_latlon or len(self.polygon_latlon) < 3:
      logger.warning("No valid polygon set. Cannot generate path.")
      return

    self.path = self.compute_path(self.polygon_latlon)  # Compute path from the search area polygon received
    logger.info("Generated path with %d waypoints", len(self.path))

    if hasattr(self.pathfinding_controller, 'set_path'):
      self.pathfinding_controller.set_path(np.array(self.path))
      logger.debug("Updated pathfinding controller with new path")

    self._send_path_to_client()

  def _send_path_to_client(self, sid=None):
    """Convert self.path to lat/lng and send it to the web UI for the map overlay.

    `sid` sends it to one client, for the connect-time resync. The default
    broadcasts, which is what a freshly generated path wants: every open
    tab is drawing the same map.
    """
    try:
      lat_lng_path = self.convert_enu_to_lat_long(self.path)
      logger.debug("Converted path to lat/lng: %d points", len(lat_lng_path))
      self.web_server.show_robot_path(lat_lng_path, sid)
    except Exception:
      logger.exception("Error in coordinate conversion or web interface")

  def set_path_polygon(self, data):  # Callback for when a new search area polygon is received
    new_polygon_latlon = data['polygon_points']
    logger.info("Polygon received with %d lat/lon points", len(new_polygon_latlon))

    if new_polygon_latlon:
      estimated = self._estimate_polygon_waypoints(new_polygon_latlon)
      if estimated > MAX_ESTIMATED_WAYPOINTS:
        logger.error(
          "Rejecting polygon: estimated ~%d waypoints exceeds cap of %d. "
          "Either redraw a smaller area or increase lane spacing / waypoint interval.",
          estimated, MAX_ESTIMATED_WAYPOINTS,
        )
        self.web_server.send_polygon_rejected(estimated, MAX_ESTIMATED_WAYPOINTS)
        return

      min_lat = min(point[0] for point in new_polygon_latlon)
      min_lon = min(point[1] for point in new_polygon_latlon)
      self.gps.set_enu_origin(min_lat, min_lon, self.reference_altitude)
      logger.info("Set ENU origin to polygon lower-left corner: lat=%.6f, lon=%.6f", min_lat, min_lon)

      # Send ENU origin to frontend for immediate display
      self.web_server.show_enu_origin(min_lat, min_lon)

    self.polygon_latlon = new_polygon_latlon
    self.save_parameters_callback()  # Persist polygon + current config together
    self.update_path()

  def _estimate_polygon_waypoints(self, polygon_latlon):
    """Estimate the lawnmower waypoint count for a polygon without generating it.

    Lawnmower path length is roughly area / lane_spacing, and resampling at
    waypoint_interval gives count ~= length / waypoint_interval.
    """
    enu_points = []
    for lat, lon in polygon_latlon:
      x, y, _ = self.gps.gps_to_xy(lat, lon, self.reference_altitude)
      enu_points.append((x, y))
    if len(enu_points) < 3:
      return 0
    # Shoelace area in m^2.
    area = 0.0
    for i in range(len(enu_points)):
      x1, y1 = enu_points[i]
      x2, y2 = enu_points[(i + 1) % len(enu_points)]
      area += x1 * y2 - x2 * y1
    area = abs(area) / 2.0
    lane_spacing = self.config_parameters['spacing_m']
    waypoint_interval = self.config_parameters['waypoint_interval_m']
    if lane_spacing <= 0 or waypoint_interval <= 0:
      return 0
    return int(area / (lane_spacing * waypoint_interval))


  def save_parameters_callback(self):
    """Save all current parameters to JSON file"""
    try:
      parameters_data = {
        "config_parameters": self.config_parameters.copy(),
        "polygon_points": self.polygon_latlon.copy() if self.polygon_latlon else [],
        "timestamp": time.time()
      }
      
      with self._save_file_lock:
        with open(self.parameters_save_file, 'w') as f:
          json.dump(parameters_data, f, indent=2)

      logger.info("Parameters saved successfully to %s", self.parameters_save_file)

    except Exception:
      logger.exception("Error saving parameters")

  def _persist_config_keys(self, values):
    """Merge `values` into the saved config_parameters, leaving the rest alone.

    Unlike save_parameters_callback, this writes only the given keys, so
    unsaved live tweaks to other parameters stay unsaved. A missing save
    file starts a new one holding just these keys, which restore merges
    over the code defaults like any other partial file. An unreadable one
    is left untouched rather than replaced: it may still be recoverable by
    hand, and Save Parameters overwrites it anyway.

    Written to a sibling temp file and renamed over the original, so a
    crash mid-write cannot leave a truncated save file behind.

    Returns True when the values were written.
    """
    path = self.parameters_save_file
    try:
      with self._save_file_lock:
        if os.path.exists(path):
          with open(path, 'r') as f:
            parameters_data = json.load(f)
          if not isinstance(parameters_data, dict):
            raise ValueError(f"{path} does not hold a JSON object")
        else:
          parameters_data = {}
        config = parameters_data.get("config_parameters")
        if not isinstance(config, dict):
          config = {}
        config.update(values)
        parameters_data["config_parameters"] = config
        parameters_data["timestamp"] = time.time()
        tmp_path = path + ".tmp"
        with open(tmp_path, 'w') as f:
          json.dump(parameters_data, f, indent=2)
        os.replace(tmp_path, path)
    except Exception:
      logger.exception("Could not save %s to %s", sorted(values), path)
      return False
    logger.info("Saved %s to %s", sorted(values), path)
    return True

  def restore_parameters_callback(self):
    """Load config + polygon from saved_parameters.json and rebuild the path.

    Startup only. This used to also run on every websocket connect, which
    rebuilt the controller and reset the waypoint index - so a browser tab
    reconnecting mid-scan (phone screen lock, Wi-Fi blip) sent the robot
    back to the first waypoint. Connects now go through
    sync_client_callback(), which only sends state and touches nothing.
    """
    try:
      if not os.path.exists(self.parameters_save_file):
        logger.warning("Parameters file %s not found", self.parameters_save_file)
        return

      with open(self.parameters_save_file, 'r') as f:
        parameters_data = json.load(f)

      # Restore unified configuration parameters
      if "config_parameters" in parameters_data:
        self.config_parameters.update(parameters_data["config_parameters"])
        logger.debug("Restored unified config parameters: %s", self.config_parameters)
        
        # Update audio detection mode and threshold
        self._apply_audio_detection()
        
        # Reinitialize pathfinding controller with restored parameters
        self.initialize_pathfinding_controller()
        self.vesc_controller.set_parameters(self.config_parameters)
        self.linear_driver.set_parameters(self.config_parameters)
        self.rotation_driver.set_parameters(self.config_parameters)
        logger.info("Rotation driver track width: %.3f m", self.rotation_driver.track_width_m)
        # The watchdog needs this fan-out too: without it a saved
        # failsafe_enabled=0 shows as disabled in the UI while the watchdog
        # goes on enforcing the compiled-in defaults.
        self.motion_watchdog.set_parameters(self.config_parameters)
        self.sensors.set_heading_correction(self.config_parameters["heading_correction_deg"])
        self.sensors.set_magnetic_declination(self.config_parameters["magnetic_declination_deg"])
      
      # Restore polygon - set ENU origin and recompute the lawnmower path so
      # self.path stays in sync with the restored polygon. Mirrors
      # set_path_polygon's "estimate first, only set origin if accepted"
      # pattern; shoelace area is translation-invariant so the estimate doesn't
      # depend on which ENU origin happens to be active.
      if "polygon_points" in parameters_data and parameters_data["polygon_points"]:
        candidate = parameters_data["polygon_points"]
        estimated = self._estimate_polygon_waypoints(candidate)
        if estimated > MAX_ESTIMATED_WAYPOINTS:
          logger.error(
            "Saved polygon rejected on restore: estimated ~%d waypoints exceeds cap of %d. "
            "Starting with no search area; redraw one in the UI.",
            estimated, MAX_ESTIMATED_WAYPOINTS,
          )
        else:
          min_lat = min(point[0] for point in candidate)
          min_lon = min(point[1] for point in candidate)
          self.gps.set_enu_origin(min_lat, min_lon, self.reference_altitude)
          self.polygon_latlon = candidate
          self.update_path()
          logger.info("Restored polygon with %d points", len(self.polygon_latlon))

      logger.info("Parameters restored successfully from %s", self.parameters_save_file)

    except Exception:
      logger.exception("Error restoring parameters")

  def sync_client_callback(self, sid=None):
    """Push the current state to a freshly connected web client.

    `sid` is the client that just connected (or asked for a re-sync), so
    only that tab gets the resync and the others are left alone; None
    broadcasts to every connected client.

    Read-only: nothing here touches the controller, the path, or the save
    file, so a reconnect mid-scan changes nothing about the scan.
    """
    self.web_server.send_parameters({
      'config_parameters': dict(self.config_parameters),
      'polygon_points': [list(point) for point in self.polygon_latlon],
    }, sid)
    if self.polygon_latlon:
      lat_0, lon_0, _ = self.gps.get_enu_origin()
      self.web_server.show_enu_origin(lat_0, lon_0, sid)
    self._send_path_to_client(sid)
    self.audio_telemetry.send_history(sid)

  def audio_listen_callback(self, sid, enabled):
    """A web client turned Listen on or off (or disconnected)."""
    self.audio_stream.set_listening(sid, enabled)

  def _apply_audio_detection(self):
    """Push audio_detection_mode and its threshold to the audio monitor."""
    mode = self.config_parameters.get("audio_detection_mode")
    if mode not in ("beep", "peak"):
      logger.warning("Unknown audio_detection_mode %r - using beep", mode)
      mode = "beep"
    key = "beep_threshold_db" if mode == "beep" else "audio_threshold"
    min_chunks = max(1, int(float(self.config_parameters.get("detection_min_chunks", 1))))
    metals = self.config_parameters.get("detect_metals", "non_ferrous")
    if metals not in ("non_ferrous", "all"):
      logger.warning("Unknown detect_metals %r - using non_ferrous", metals)
      metals = "non_ferrous"
    self.audio_monitor.set_mode(mode)
    self.audio_monitor.set_audio_threshold(float(self.config_parameters[key]))
    self.audio_monitor.set_min_chunks_above(min_chunks)
    self.audio_monitor.set_reject_ferrous(metals == "non_ferrous")
    get = lambda name, default: float(self.config_parameters.get(name, default))
    lockout = get("ferrous_lockout_s", 1.0)
    self.audio_monitor.configure_tone_events(
      margin_db=get("ferrous_tone_margin_db", 0.0), lockout_s=lockout,
      gap_s=get("tone_event_gap_s", 0.25), coin_min_s=get("coin_min_tone_s", 0.2),
      iron_min_s=get("iron_min_tone_s", 0.2))
    self.audio_monitor.set_min_event_interval(
      float(self.config_parameters.get("detection_debounce_s", 0.2)))
    logger.info("Metal detection: %s mode, threshold %s = %s, %d chunk(s) in a row, metals: %s"
                " (ferrous lockout %.2f s)",
                mode, key, self.config_parameters[key], min_chunks, metals, lockout)

  def save_audio_clip_callback(self, label=None):
    """Save the last stretch of raw detector audio to AUDIO_CLIP_DIR.

    For finding the beep's frequency offline: hear a beep (or run the
    motors), then save. Returns the web UI reply: the path on the bot and
    the seconds written, or an error.
    """
    try:
      path, seconds = self.audio_monitor.save_clip(
        AUDIO_CLIP_DIR, None if label is None else str(label))
    except Exception as e:
      logger.exception("Saving the detector audio clip failed")
      return {'ok': False, 'error': str(e)}
    return {'ok': True, 'path': path, 'seconds': round(seconds, 1)}

  def _audio_status(self):
    """What the robot is doing, for the audio chart. Runs on the publisher thread.

    `armed` means a level above threshold right now would start a search
    (the same test _handle_scanning_state makes); `cooldown` is SCANNING
    with the detector still ignored after the last search.
    """
    state = self.state
    scanning = state == State.SCANNING
    in_cooldown = self._time() < self._detector_ignored_until
    return {
      'state': state.name,
      'armed': scanning and not in_cooldown,
      'cooldown': scanning and in_cooldown,
      'searching': state in SEARCH_STATES,
      'vacuum_on': bool(getattr(self.vacuum, 'vacuum_on', False)),
    }

  def compute_path(self, polygon_latlon):
    # Convert lat/lon polygon to ENU coordinates for the lawnmower algorithm
    polygon_enu = []
    for lat, lon in polygon_latlon:
      x, y, alt = self.gps.gps_to_xy(lat, lon, self.reference_altitude)
      polygon_enu.append((x, y))
    
    self.lawnmower_controller.set_polygon(polygon_enu)  # Set search area polygon in ENU coordinates
    
    # Check for waypoint interval vs lane spacing issue
    lane_spacing = self.config_parameters['spacing_m']
    waypoint_interval = self.config_parameters["waypoint_interval_m"]
    
    if waypoint_interval > lane_spacing:
      logger.warning(
        "Waypoint interval (%sm) is larger than lane spacing (%sm). "
        "This may cause some lanes to appear missing or have different visual spacing. "
        "Use waypoint interval <= lane spacing for best results.",
        waypoint_interval, lane_spacing,
      )
    
    # Generate ENU path using lawnmower algorithm
    raw_waypoints_xy = self.lawnmower_controller.lawnmower(spacing=lane_spacing,
                                                  angle_deg=self.config_parameters['sweep_angle_deg'])

    # Resample the path with the specified waypoint interval
    waypoints_xy = self.lawnmower_controller.resample_polyline(raw_waypoints_xy, interval=waypoint_interval)
    
    logger.debug("Generated raw lawnmower path with %d points", len(raw_waypoints_xy))
    logger.debug("Resampled to %d points with %sm interval", len(waypoints_xy), waypoint_interval)
    
    return waypoints_xy

  def convert_enu_to_lat_long(self, waypoints_xy):
    """Convert ENU waypoints back to lat/lon coordinates using sensors"""
    lat_lon_points = []
    
    for i, (x, y) in enumerate(waypoints_xy):
      try:
        lat, lon, alt = self.gps.xy_to_gps(x, y, self.reference_altitude)
        lat_lon_points.append([lat, lon])
          
      except Exception as e:
        logger.warning("Error converting point %d (%s, %s): %s", i, x, y, e)
        # Continue with other points
        
    return lat_lon_points

  def set_state(self, state):
    logger.info("Transitioning from %s to %s", self.state, state)
    # Reset search state when entering BACKUP from a different state
    if state == State.BACKUP and self.state != State.BACKUP:
      self.search_start_time = 0
    self.state = state
    

  def clear_motion_latch_callback(self):
    """Operator asserts the hardware is healthy again.

    A latched fault (a wedged BNO085) inhibits every kind of motion, so
    without this the only recovery is SSH plus a process restart. Note that
    the latch re-trips on the next tick if the Arduino is still reporting
    imu_dead - clearing it is an assertion, not an override.
    """
    self.motion_watchdog.reset_latch()

  def zero_heading_callback(self):
    """Make the current heading read 0 and keep it that way across restarts.

    The calibration workflow: lay a phone flat against the robot, turn the
    robot until the phone compass reads 0 (true north), press Zero Heading.
    This sets heading_correction_deg so the compass heading reads exactly 0
    right now, saves just that key, and pushes the new value to every open
    tab's Heading Correction field.

    Runs on the web server's threadpool, like set_unified_parameters_callback,
    and follows the same pattern: update config_parameters, then fan the
    value out through the idempotent sensors setter.

    With the IMU reported dead, or an IMU read that fails or returns
    garbage, it changes nothing: a stale or bogus raw heading would save a
    wrong correction that outlives the fault.
    """
    gnss = self._last_gnss_data or {}
    if gnss.get("imu_dead") is True or gnss.get("do_imu") is False:
      logger.warning("Zero Heading ignored: the IMU is reported dead (do_imu=%s, imu_dead=%s)",
                     gnss.get("do_imu"), gnss.get("imu_dead"))
      return
    try:
      raw = self.sensors.get_raw_heading_deg()
    except Exception as e:
      logger.warning("Zero Heading ignored: could not read the IMU heading: %s", e)
      return

    # Not a refusal: the press is the operator's call. But a magnetometer
    # that has not converged reads off, and the correction saved here
    # outlives that, so say so where the operator is looking.
    try:
      mag_status = self.sensors.get_mag_calibration_status()
    except Exception as e:
      mag_status = None
      logger.warning("Zero Heading: could not read the magnetometer calibration status: %s", e)
    if mag_status is not None and mag_status < 3:
      logger.warning("Zero Heading: magnetometer calibration status is %s of 3; the saved "
                     "correction may be off until it converges, so re-zero once it reads 3",
                     mag_status)

    old = self.config_parameters["heading_correction_deg"]
    new = correction_to_zero(raw, self.config_parameters["magnetic_declination_deg"])
    self.config_parameters["heading_correction_deg"] = new
    self.sensors.set_heading_correction(new)
    logger.info("Zero Heading: heading_correction_deg %s -> %s (raw IMU heading %.2f, declination %s)",
                old, new, raw, self.config_parameters["magnetic_declination_deg"])
    self._persist_config_keys({"heading_correction_deg": new})
    self.web_server.send_config_values({"heading_correction_deg": new})


  def _straight_drive_direction(self):
    """(direction, mode) for the heading-bias monitor.

    direction is +1 forward, -1 reverse, None when nothing is driving the
    robot in a straight line. A linear driver (backup, creep, manual
    forward/backward) drives straight in the sign of its target; SCANNING
    follows the path forwards. Rotations are never straight.
    """
    if self.rotation_driver.active:
      return None, None
    if self.linear_driver.active:
      return (1 if self.linear_driver.target >= 0 else -1), "drive"
    if self.state == State.SCANNING:
      return 1, "scan"
    return None, None

  def _update_heading_monitor(self, x, y, heading, gnss_data):
    """Feed the heading-bias monitor. Never raises: it is diagnostics only,
    and an error here must not cost the tick its pose snapshot."""
    try:
      direction, mode = self._straight_drive_direction()
      correction = self.config_parameters["heading_correction_deg"]
      # Anything that moves the heading reference invalidates the samples
      # taken so far. Zero Heading writes heading_correction_deg, so the
      # correction covers it too.
      frame_key = (correction, self.config_parameters["magnetic_declination_deg"])
      self.track_monitor.heading.update(
        x, y, heading, gnss_data, direction, mode=mode,
        frame_key=frame_key, heading_correction_deg=correction)
      self.track_monitor.maybe_log_summary()
    except Exception:
      logger.exception("Heading-bias monitor failed")

  def _update_cross_track_monitor(self, x, y):
    """Feed the cross-track monitor. Never raises, like the heading one."""
    try:
      self.track_monitor.cross_track.update(
        x, y, self.path, self.pathfinding_controller.current_waypoint_index)
    except Exception:
      logger.exception("Cross-track monitor failed")

  def _track_monitor_status(self):
    try:
      return self.track_monitor.status()
    except Exception:
      logger.exception("Track monitor status failed")
      return {}

  def update_position_tracking(self):
    """Update position tracking data for web interface (called from main thread)"""
    try:
      # Get RTK status and GNSS debugging info for web display. This goes
      # first because a new-enough sketch also folds this tick's position,
      # heading and magnetometer calibration into the same payload, and then
      # the whole telemetry read is this one Bridge round-trip instead of six.
      with timer("upt:get_gnss_info"):
        gnss_info = self.gps.get_gnss_info()
      gnss_data = json.loads(gnss_info) if gnss_info else {}
      self._last_gnss_data = gnss_data
      rtk_status_text = self._get_rtk_status_text(gnss_data.get('fix_t'))

      # An older flashed sketch has none of those keys, so fall back to the
      # individual calls. That keeps this deployable ahead of the sketch: it
      # behaves exactly as before until the new firmware is flashed, and only
      # gets faster afterwards.
      pose_keys = ('lat', 'lon', 'alt', 'heading')
      pose_from_gnss = all(gnss_data.get(key) is not None for key in pose_keys)

      if pose_from_gnss:
        # One snapshot. The sketch copies lat/lon/alt out of a single PVT
        # under a lock, so they are one fix. The separate get_latitude /
        # get_longitude / get_altitude reads below can straddle a new PVT at
        # 5Hz and mix two fixes into one position.
        gps_lat = gnss_data['lat']
        gps_long = gnss_data['lon']
        altitude_msl = gnss_data['alt']
        # "heading" is the raw compass value get_heading returns, so it needs
        # the same mounting correction, declination and ENU conversion that
        # get_imu_heading_enu applies.
        heading = self.sensors.heading_deg_to_enu(gnss_data['heading'])
      else:
        # Get current position and heading
        with timer("upt:get_gps_coordinates"):
          gps_lat, gps_long = self.gps.get_gps_coordinates()

        with timer("upt:get_imu_heading_enu"):
          heading = self.sensors.get_imu_heading_enu()  # Use ENU coordinate system
        with timer("upt:get_altitude"):
          altitude_msl = self.gps.get_altitude()

      # Send to web interface (convert radians back to degrees for display)
      heading_deg = math.degrees(heading)
      # Get ENU coordinates for web display
      x, y, altitude = self.gps.gps_to_xy(gps_lat, gps_long, altitude_msl)

      # Stash the sensor snapshot on self so _run_navigation_calculations
      # (which runs next in the same driver-idle tick) can reuse it instead
      # of making another round of Bridge calls. Each Bridge round-trip costs
      # ~15-20ms of Arduino CPU; firing 4 duplicate calls per tick was
      # starving the Arduino loop so it almost never drained fresh GNSS PVT
      # packets (measured: 0.24Hz updates against a 20Hz receiver config).
      self._pose_snapshot = (gps_lat, gps_long, heading, x, y)

      self._update_heading_monitor(x, y, heading, gnss_data)

      # Detect a fresh fix by Arduino-side pvt_count advancing and record
      # the wall-clock delta. This decouples the measurement from how
      # often Python polls — if pvt_count jumps by N between ticks we
      # still only see one "fresh fix" event, but the delta reflects the
      # interval between the two ticks where the count last changed.
      pvt_count = gnss_data.get('pvt_count')
      now_ts = time.time()
      if pvt_count is not None and pvt_count != self._last_pvt_count:
        if self._last_pvt_ts is not None:
          self._gps_update_interval_ms = (now_ts - self._last_pvt_ts) * 1000.0
        self._last_pvt_count = pvt_count
        self._last_pvt_ts = now_ts

      # Extract DOP values from gnss_info JSON
      pdop = None
      hdop = None
      vdop = None
      
      if gnss_info:
        try:
          pdop = gnss_data.get('pdop')
          hdop = gnss_data.get('hdop')
          vdop = gnss_data.get('vdop')
        except (json.JSONDecodeError, AttributeError) as e:
          logger.warning("Error parsing GNSS info: %s", e)
      
      # Get magnetometer calibration status. Same deal as the pose above: the
      # new sketch reports it in the GNSS payload, an older one does not and
      # needs its own Bridge round-trip. This key is independent of the pose
      # ones, so a half-upgraded payload still saves whatever it can.
      mag_calibration_status = gnss_data.get('mag_cal')
      if mag_calibration_status is None:
        with timer("upt:get_mag_calibration_status"):
          mag_calibration_status = self.sensors.get_mag_calibration_status()

      # The sketch's motor dead-man (if the deployed build has it) counts how
      # many times it had to stop the wheels because Python went quiet.
      # Log each new trip once; it means a control tick took >1.5 s.
      deadman_trips = gnss_data.get('deadman_trip_count')
      if deadman_trips is not None:
        if self._last_deadman_trips is not None and deadman_trips > self._last_deadman_trips:
          logger.error("Arduino motor dead-man tripped (%s total): no motor command "
                       "reached the sketch for >1.5s, wheels were zeroed", deadman_trips)
        self._last_deadman_trips = deadman_trips

      # Tachometer reads the sketch threw away because the other wheel's
      # VESC answered them (read_tachometer() in the sketch). Before that
      # check existed, one of these at the start of a drive sent a manual
      # jog off at full speed. A rising count means late VESC replies.
      tacho_wrong = gnss_data.get('vesc_tacho_wrong_count')
      if tacho_wrong is not None:
        if self._last_vesc_tacho_wrong is not None and tacho_wrong > self._last_vesc_tacho_wrong:
          logger.warning("Arduino rejected %d tachometer read(s) answered by the wrong VESC (%s total)",
                         tacho_wrong - self._last_vesc_tacho_wrong, tacho_wrong)
        self._last_vesc_tacho_wrong = tacho_wrong
      
      # Prepare position data dictionary
      position_data = {
        'loc_lat': gps_lat,
        'loc_long': gps_long,
        'heading': heading_deg,
        'enu_x': x,
        'enu_y': y,
        'enu_z': altitude,
        'rtk_status': gnss_data.get('fix_t'),
        'rtk_status_text': rtk_status_text,
        'rtk_accuracy': gnss_data.get('acc'),
        'satellite_count': gnss_data.get('sat_c'),
        'signal_strength': gnss_data.get('sat_s'),
        'gnss_info': gnss_info,
        'mag_calibration_status': mag_calibration_status,
        'pdop': pdop,
        'hdop': hdop,
        'vdop': vdop,
        'gps_update_interval_ms': self._gps_update_interval_ms,
        'pvt_count': gnss_data.get('pvt_count'),
        'pvt_gap_last_ms': gnss_data.get('pvt_gap_last_ms'),
        'pvt_gap_max_ms': gnss_data.get('pvt_gap_max_ms'),
        'loop_gps_max_ms': gnss_data.get('loop_gps_max_ms'),
        'pvt_age_ms': gnss_data.get('pvt_age_ms'),
        'do_gps': gnss_data.get('do_gps'),
        'do_imu': gnss_data.get('do_imu'),
        'imu_dead': gnss_data.get('imu_dead'),
        'imu_since_last_event_ms': gnss_data.get('imu_since_last_event_ms'),
        'imu_event_count': gnss_data.get('imu_event_count'),
        # RTK carrier solution (0 none, 1 float, 2 fixed) and whether the
        # receiver is applying differential corrections at all.
        'rtk_carrier': gnss_data.get('carr'),
        'rtk_diff_soln': gnss_data.get('diff'),
        'deadman_trip_count': deadman_trips,
        # For the web UI's state pill. The audio-level packets carry the
        # state too, but stop when the mic does.
        'robot_state': self.state.name,
        # Metal detector health. A dead capture thread means no detection
        # at all, which is invisible from the map.
        'audio_alive': self.audio_monitor.is_alive(),
        'audio_level': self.audio_monitor.last_level(),
        'audio_chunk_age_s': self.audio_monitor.last_chunk_age_s(),
        **self.motion_watchdog.status(),
        **self._track_monitor_status(),
        # Pre-formatted position strings
        'gps_position_text': f"{gps_lat:.6f}, {gps_long:.6f}",
        'gps_update_interval_text': (
          f"{self._gps_update_interval_ms:.0f} ms"
          if self._gps_update_interval_ms is not None else "N/A"
        ),
        'enu_position_text': f"X: {x:.3f}m, Y: {y:.3f}m, Z: {altitude:.3f}m"
      }
      
      self.web_server.show_robot_position(position_data)
      
    except Exception:
      # Drop the pose snapshot too. The exception is swallowed here so one
      # bad Bridge round-trip doesn't kill the loop, but a pose we failed to
      # refresh must not be handed to the navigation controller as if it
      # were current.
      self._pose_snapshot = None
      logger.exception("Error in position tracking")
