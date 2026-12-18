"""Fake hardware objects for the dev harness.

Each class implements only the methods that StateMachine actually calls on
its real counterpart. Method signatures match the real classes so they can
be used as drop-in replacements.
"""
import json
import math
import random
import time

import numpy as np
import pymap3d

from audio_spectrum import AudioRing, SpectrumAnalyzer, clip_path


class FakeSensors:
    """IMU stand-in.

    Uncoupled (the default) the heading just drifts slowly so the marker
    visibly rotates. Coupled to a FakeVESCController it reports that
    controller's dead-reckoned yaw, which is what lets RotateToYaw in
    heading mode (the waggle) actually converge in the harness instead of
    running to its timeout.

    It models an IMU mounted square to the chassis, reading magnetic north:
    the raw heading is the true heading minus the world's declination, and
    the reported heading adds the configured correction and declination
    back the way the real Sensors does. With the default config (correction
    0, declination 7.6) the reported ENU heading is exactly the simulated
    yaw, as before; a nonzero correction skews it, as it would on the bot.
    That is what makes Zero Heading observable in the harness: after it,
    the heading reads 0.
    """

    # The simulated world's declination, matching the code default for
    # magnetic_declination_deg.
    WORLD_DECLINATION_DEG = 7.6

    def __init__(self, vesc=None):
        self._start = time.time()
        self._vesc = vesc
        self.heading_correction_deg = 0.0
        self.magnetic_declination_deg = self.WORLD_DECLINATION_DEG

    def _true_enu_yaw(self):
        if self._vesc is not None:
            self._vesc.integrate()
            return self._vesc.yaw
        return 0.15 * (time.time() - self._start)

    def get_raw_heading_deg(self):
        true_compass = (90.0 - math.degrees(self._true_enu_yaw())) % 360.0
        return (true_compass - self.WORLD_DECLINATION_DEG) % 360.0

    def get_imu_heading_enu(self):
        # Returns radians in (-pi, pi].
        return self.heading_deg_to_enu(self.get_raw_heading_deg())

    def set_heading_correction(self, degrees):
        self.heading_correction_deg = float(degrees)

    def set_magnetic_declination(self, degrees):
        self.magnetic_declination_deg = float(degrees)

    def get_mag_calibration_status(self):
        return 3  # "fully calibrated"

    def heading_deg_to_enu(self, raw_heading_deg):
        """Raw compass degrees -> ENU radians, mirroring Sensors.heading_deg_to_enu.

        StateMachine calls this on the "heading" key when the sketch puts one
        in get_gnss_info; get_imu_heading_enu() goes through it too, so the two
        routes agree by construction. Adds the correction and declination the
        way the real Sensors does.
        """
        compass = (raw_heading_deg + self.heading_correction_deg
                   + self.magnetic_declination_deg) % 360.0
        enu = math.radians(90.0 - compass)
        return (enu + math.pi) % (2 * math.pi) - math.pi

class FakeVacuum:
    def __init__(self):
        self._on = False

    @property
    def vacuum_on(self):
        # Same name as the real Vacuum's attribute; the audio chart reads it.
        return self._on

    def turn_on_vacuum(self):
        if not self._on:
            print("[fake vacuum] on")
            self._on = True

    def turn_off_vacuum(self, force=False):
        # force mirrors the real Vacuum: drive the relay low even when this
        # object already believes the vacuum is off.
        if self._on or force:
            if self._on:
                print("[fake vacuum] off")
            self._on = False


class FakeGPS:
    """A GPS that returns a slow circular walk in lat/lon.

    Starts centered on `center_lat` / `center_lon`. Real pymap3d math is
    used for gps_to_xy / xy_to_gps so StateMachine.compute_path produces
    the same output it would on the bot.
    """

    def __init__(self, center_lat=39.7392, center_lon=-104.9903, altitude=1600.0, vesc=None,
                 telemetry_in_gnss_info=False):
        self.center_lat = center_lat
        self.center_lon = center_lon
        self._altitude = altitude
        self._start = time.time()
        # Off by default: the harness and most tests want the fallback path,
        # where lat/lon/alt/heading/mag_cal each cost their own Bridge call.
        # Switch it on (constructor arg or attribute) to imitate a bot running
        # the sketch that folds all of them into get_gnss_info.
        self.telemetry_in_gnss_info = telemetry_in_gnss_info
        # When coupled, position comes from the controller's dead-reckoned
        # ENU pose instead of the circular walk, so the harness robot really
        # follows the lawnmower path on the map.
        self._vesc = vesc

        # ENU origin, set by state_machine via set_enu_origin. Match the
        # attribute names used by the real GPS class.
        self.lat_0 = center_lat
        self.long_0 = center_lon
        self.h_0 = altitude

    def set_robot_center(self, lat, lon):
        """Dev helper: move the fake robot to a new location (e.g., to sit
        over a saved polygon so the walk is visible on the map)."""
        self.center_lat = lat
        self.center_lon = lon

    def process_rtcm_queue(self, time_budget_s=0.1):
        pass

    def _latlon(self):
        """Where the fake robot is right now.

        get_gps_coordinates() and get_gnss_info() both go through here rather
        than through each other, so a subclass can make the two routes report
        different things - which is how a test tells which one a caller used.
        """
        if self._vesc is not None:
            self._vesc.integrate()
            lat, lon, _ = self.xy_to_gps(self._vesc.x, self._vesc.y, self._altitude)
            return lat, lon
        dt = time.time() - self._start
        radius_deg = 2e-5  # ~2m in lat
        lat = self.center_lat + radius_deg * math.sin(dt * 0.3)
        lon = self.center_lon + radius_deg * math.cos(dt * 0.3)
        return lat, lon

    def get_gps_coordinates(self):
        return self._latlon()

    def get_altitude(self):
        return self._altitude

    def get_gnss_info(self):
        # Represents a healthy bot: an RTK-fixed receiver reports centimetre
        # accuracy, not the half-metre this used to claim. The motion
        # failsafe inhibits autonomy past failsafe_max_pos_err_m (0.50m by
        # default), so the old placeholder would have parked the dev harness
        # in a permanent failsafe hold. Edit these to exercise the failsafe.
        info = {
            "fix_t": 3,
            "acc": 0.02,
            # RTK fixed with corrections applied, as the sketch reports it
            # ("carr" 2 = fixed). The heading-bias monitor only samples on
            # an RTK-fixed position.
            "carr": 2,
            "diff": True,
            "sat_c": 12,
            "sat_s": 42.0,
            "pdop": 1.2,
            "hdop": 0.8,
            "vdop": 1.0,
            "do_gps": True,
            "do_imu": True,
            "imu_dead": False,
            "pvt_age_ms": 200,
            "pvt_count": self._pvt_count(),
        }
        if self.telemetry_in_gnss_info:
            lat, lon = self._latlon()
            info.update({
                "lat": lat,
                "lon": lon,
                "alt": self._altitude,
                "heading": self._raw_heading_deg(),
                "mag_cal": 3,  # matches FakeSensors.get_mag_calibration_status
            })
        return json.dumps(info)

    def _raw_heading_deg(self):
        """The IMU's raw (magnetic) compass heading, as get_heading reports.

        Coupled to a controller this mirrors its dead-reckoned ENU yaw the
        same way FakeSensors.get_raw_heading_deg does, so a harness run with
        telemetry_in_gnss_info on steers the same as one with it off.
        Uncoupled it is a constant, which keeps tests deterministic: true east,
        i.e. an ENU heading of 0 with FakeSensors' default config.
        """
        true_compass = 90.0
        if self._vesc is not None:
            self._vesc.integrate()
            true_compass = (90.0 - math.degrees(self._vesc.yaw)) % 360.0
        return (true_compass - FakeSensors.WORLD_DECLINATION_DEG) % 360.0

    def _pvt_count(self):
        """Advance like a real 5Hz receiver so the UI's update-interval
        readout and the failsafe's staleness check see a live counter."""
        return int((time.time() - self._start) * 5)

    def gps_to_xy(self, gps_lat, gps_long, gps_alt):
        east, north, up = pymap3d.enu.geodetic2enu(
            gps_lat, gps_long, gps_alt, self.lat_0, self.long_0, self.h_0
        )
        return east, north, up

    def xy_to_gps(self, east, north, altitude):
        lat, lon, alt = pymap3d.enu.enu2geodetic(
            east, north, altitude, self.lat_0, self.long_0, self.h_0
        )
        return lat, lon, alt

    def set_enu_origin(self, lat, lon, alt):
        self.lat_0 = lat
        self.long_0 = lon
        self.h_0 = alt
        # Keep the fake walk inside the polygon whose corner we just got.
        self.set_robot_center(lat, lon)
        if self._vesc is not None:
            # A coupled robot starts at the new origin (the polygon's
            # lower-left corner) rather than carrying its old ENU offset
            # into a frame where that offset means somewhere else.
            self._vesc.x = 0.0
            self._vesc.y = 0.0

    def get_enu_origin(self):
        return self.lat_0, self.long_0, self.h_0


class FakeVESCController:
    """Motors that integrate the commanded wheel speeds into odometry and a
    dead-reckoned ENU pose.

    On its own this is enough for DriveLinearDistance to run to completion
    in the harness. Hand the same instance to FakeSensors / FakeGPS and the
    harness closes the loop: the waggle converges on the integrated yaw and
    the robot follows the lawnmower path on the map.
    """

    def __init__(self, track_width=0.583):
        self._params = {}
        self.track_width = track_width
        self._speed_left = 0.0
        self._speed_right = 0.0
        self._last_integrate = time.monotonic()
        # Per-wheel odometry (m) and what was reported at the last sample.
        self._odo_left = 0.0
        self._odo_right = 0.0
        self._sampled_left = 0.0
        self._sampled_right = 0.0
        # Dead-reckoned pose in the ENU frame: metres, radians CCW from east.
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

    def integrate(self):
        """Advance odometry and pose by the time elapsed at the current speeds."""
        now = time.monotonic()
        dt = now - self._last_integrate
        self._last_integrate = now
        dl = self._speed_left * dt
        dr = self._speed_right * dt
        self._odo_left += dl
        self._odo_right += dr
        forward = 0.5 * (dl + dr)
        dyaw = (dr - dl) / self.track_width
        mid_yaw = self.yaw + 0.5 * dyaw
        self.x += forward * math.cos(mid_yaw)
        self.y += forward * math.sin(mid_yaw)
        self.yaw = (self.yaw + dyaw + math.pi) % (2 * math.pi) - math.pi

    def stop(self):
        self.set_speed_m_per_s(0.0, 0.0)

    def release(self):
        self.set_speed_m_per_s(0.0, 0.0)

    def set_speed_m_per_s(self, speed_left, speed_right):
        self.integrate()  # bank the distance covered at the old speeds first
        self._speed_left = speed_left
        self._speed_right = speed_right

    def distance_travelled_since_last_sample(self):
        self.integrate()
        dl = self._odo_left - self._sampled_left
        dr = self._odo_right - self._sampled_right
        self._sampled_left = self._odo_left
        self._sampled_right = self._odo_right
        return dl, dr

    def set_parameters(self, params):
        self._params = dict(params)


class FakeAudioMonitor:
    """Stands in for AudioMonitor. Never reports metal (is_above is always
    False), but drain_levels() makes up a plausible level trace - a noisy
    floor with a beep every few seconds, peaking below the default
    threshold - so the web UI's audio chart has something to draw in dev.
    The same beep, plus hiss and a motor-like hum, is synthesized as raw
    audio for Listen, the spectrogram and Save Clip.
    """

    CHUNK_S = 0.025          # synthetic chunk spacing (40 Hz)
    NOISE_FLOOR = 900.0
    BEEP_EVERY_S = 6.0
    BEEP_LENGTH_S = 0.4

    SAMPLE_RATE = 16000
    BEEP_HZ = 700.0
    # Motor-like hum for the spectrogram: harmonics of MOTOR_HZ that swell
    # and fade, all below BEEP_HZ so the beep stays its own line.
    MOTOR_HZ = 110.0
    MOTOR_HARMONICS = 5

    def __init__(self, time_fn=time.time, rng=None):
        self.threshold = 10000.0
        self.mode = 'peak'
        # Threshold crossings of the synthetic trace, for the charts'
        # detection marks. is_above() still never reports metal.
        self._trace_above = False
        self._transitions = []
        # With reject_ferrous, every third synthetic beep plays as iron: a
        # ferrous hit for the charts' orange marks instead of a detection.
        self.reject_ferrous = False
        self._rises = 0
        self._trace_ferrous = False
        self._ferrous = []
        self.sample_rate = self.SAMPLE_RATE
        self._time = time_fn
        self._rng = rng or random.Random()
        self._last_t = None
        self._last_level = 0.0
        self._raw_capture = False
        self._raw_t = None
        self._np_rng = np.random.default_rng(self._rng.randrange(2**32))
        self.spectrum = SpectrumAnalyzer(self.SAMPLE_RATE)
        self.ring = AudioRing(self.SAMPLE_RATE, 30.0)
        self._spectra_t = None

    def start(self):
        pass

    def is_above(self):
        return False  # never trigger metal detection in dev

    def is_alive(self):
        return True

    def last_level(self):
        return self._last_level

    def last_chunk_age_s(self):
        return 0.0

    def set_audio_threshold(self, threshold):
        self.threshold = threshold

    def set_mode(self, mode):
        self.mode = mode

    def set_min_chunks_above(self, count):
        self.min_chunks_above = count

    def set_reject_ferrous(self, reject):
        self.reject_ferrous = reject

    def configure_tone_events(self, **params):
        self.tone_event_params = params

    def set_min_event_interval(self, seconds):
        self.min_event_interval = seconds

    def drain_ferrous_hits(self):
        drained, self._ferrous = self._ferrous, []
        return drained

    def _synthetic_level(self, t):
        if self.mode == 'beep':
            # Beep-line score in dB: ~0 between beeps, rising to 6 dB
            # during them - under the default 7 dB threshold, so dev never
            # looks like a hit the robot ignored.
            phase = t % self.BEEP_EVERY_S
            level = self._rng.gauss(0.5, 1.0)
            if phase < self.BEEP_LENGTH_S:
                level = max(level, 6.0 * math.sin(math.pi * phase / self.BEEP_LENGTH_S))
            return level
        level = max(0.0, self._rng.gauss(self.NOISE_FLOOR, 250.0))
        phase = t % self.BEEP_EVERY_S
        if phase < self.BEEP_LENGTH_S:
            # Rise and fall over the beep, topping out under 10000 so dev
            # never looks like a hit the robot ignored.
            envelope = math.sin(math.pi * phase / self.BEEP_LENGTH_S)
            level = max(level, 8000.0 * envelope + self._rng.gauss(0.0, 300.0))
        return level

    def set_raw_capture(self, enabled):
        self._raw_capture = bool(enabled)
        self._raw_t = None

    def drain_raw_chunks(self):
        """Synthesize the audio behind the level trace: hiss with a
        BEEP_HZ tone on the same BEEP_EVERY_S schedule, so the web UI's
        Listen button plays something recognizable in dev."""
        if not self._raw_capture:
            return []
        now = self._time()
        if self._raw_t is None:
            self._raw_t = now
            return []
        count = int((now - self._raw_t) * self.sample_rate)
        if count <= 0:
            return []
        samples = self._synthetic_samples(self._raw_t, count)
        self._raw_t += count / self.sample_rate
        return [samples]

    def _synthetic_samples(self, t0, count):
        """`count` samples of synthetic detector audio starting at time t0:
        hiss, the motor hum, and the BEEP_HZ tone on the level trace's
        BEEP_EVERY_S schedule."""
        t = t0 + np.arange(count) / self.sample_rate
        phase = np.mod(t, self.BEEP_EVERY_S)
        envelope = np.where(phase < self.BEEP_LENGTH_S,
                            np.sin(np.pi * np.minimum(phase, self.BEEP_LENGTH_S) / self.BEEP_LENGTH_S),
                            0.0)
        samples = (self._np_rng.normal(0.0, 300.0, count)
                   + 8000.0 * envelope * np.sin(2 * np.pi * self.BEEP_HZ * t))
        swell = 0.5 + 0.5 * math.sin(2 * math.pi * t0 / 9.0)
        for k in range(1, self.MOTOR_HARMONICS + 1):
            samples += (1500.0 * swell / k) * np.sin(2 * np.pi * self.MOTOR_HZ * k * t)
        return np.clip(samples, -32768, 32767).astype(np.int16)

    def drain_levels(self):
        now = self._time()
        if self._last_t is None:
            self._last_t = now
            return []
        count = int((now - self._last_t) / self.CHUNK_S + 1e-9)
        levels = []
        for i in range(1, count + 1):
            t = self._last_t + i * self.CHUNK_S
            levels.append((t, self._synthetic_level(t)))
        self._last_t += count * self.CHUNK_S
        for t, level in levels:
            if (level > self.threshold) != self._trace_above:
                self._trace_above = not self._trace_above
                if self._trace_above:
                    self._rises += 1
                    self._trace_ferrous = self.reject_ferrous and self._rises % 3 == 0
                    if self._trace_ferrous:
                        self._ferrous.append(t)
                if not self._trace_ferrous:
                    self._transitions.append((t, self._trace_above))
        if levels:
            self._last_level = levels[-1][1]
        return levels

    def drain_transitions(self):
        drained, self._transitions = self._transitions, []
        return drained

    # ---- Spectrogram feed ----------------------------------------------
    # _synthetic_samples run through the real SpectrumAnalyzer, one row per
    # FFT frame, so the spectrogram shows the hum and the beep in dev.

    def drain_spectra(self):
        now = self._time()
        if self._spectra_t is None:
            self._spectra_t = now
            return []
        frame_s = self.spectrum.fft_size / self.SAMPLE_RATE
        # Cap the catch-up so a long stall does not synthesize minutes.
        frames = min(int((now - self._spectra_t) / frame_s + 1e-9), 64)
        if frames <= 0:
            return []
        rows = []
        for i in range(frames):
            t0 = self._spectra_t + i * frame_s
            samples = self._synthetic_samples(t0, self.spectrum.fft_size)
            self.ring.append(samples)
            rows.append((t0 + frame_s, self.spectrum.process(samples)))
        self._spectra_t = now if frames == 64 else self._spectra_t + frames * frame_s
        return rows

    def spectrum_info(self):
        return {'sample_rate': self.SAMPLE_RATE, 'fft_size': self.spectrum.fft_size,
                'bin_hz': self.spectrum.bin_hz}

    def save_clip(self, directory, label=None):
        path = clip_path(directory, self._time(), label)
        return path, self.ring.write_wav(path)
