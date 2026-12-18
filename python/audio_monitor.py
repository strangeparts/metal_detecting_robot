from arduino.app_peripherals.microphone import Microphone
from audio_spectrum import (AudioRing, SpectrumAnalyzer, beep_line_score, clip_path, power_to_db,
                            tone_ratio_db)
from tone_events import COIN, IRON, LOCKED, ToneEventClassifier
import collections
import logging
import threading
import time
from typing import Callable, Literal, Optional
import numpy as np

logger = logging.getLogger(__name__)

# How long a coin detection from the tone-event classifier stays up
# (is_above() True). The classifier decides once, as the sound ends, so the
# flag is held long enough for the 5-10 Hz control loop to see it.
DETECTION_HOLD_S = 0.5

# The runtime Microphone's default rate, assumed when the mic object does
# not report one.
DEFAULT_SAMPLE_RATE = 16000


def _to_mono_int16(chunk: np.ndarray) -> np.ndarray:
  """A private 1-D int16 copy of the first channel of `chunk`.

  The bot's mic delivers int16 already; a float format is taken as
  normalized [-1, 1] the way ALSA delivers it.
  """
  if chunk.ndim > 1:
    chunk = chunk[:, 0]
  if chunk.dtype.kind == 'f':
    return (np.clip(chunk, -1.0, 1.0) * 32767).astype(np.int16)
  return np.array(chunk, dtype=np.int16, copy=True)


class AudioMonitor:
  """
  Non-blocking audio level monitor that reads chunks from
  `arduino.app_peripherals.microphone.Microphone` in a background thread.

  The monitor computes either:
    - "peak": max absolute sample value in each chunk, or
    - "rms": root-mean-square amplitude of each chunk, or
    - "beep": how strongly the detector's beep tone stands out, in dB,

  and compares it against a user-defined threshold. It triggers optional
  callbacks on threshold crossings and exposes the current state via
  `is_above()` so your main loop can react without blocking.

  Example:
    >>> def on_rise(level, ts):
    ...   print("Signal above threshold:", level)
    >>> def on_fall(level, ts):
    ...   print("Signal fell below threshold:", level)
    >>> mon = AudioMonitor(
    ...   device=Microphone.USB_MIC_1,
    ...   channels=1,
    ...   mode='peak',
    ...   threshold=10000,
    ...   on_rise=on_rise,
    ...   on_fall=on_fall
    ... )
    >>> mon.start()
    >>> # Do other work here...
    >>> mon.stop()
  """

  def __init__(
    self,
    # The runtime's own shorthand for the first USB microphone ("usb:1" in
    # python-apps-base 0.13). The bare string "USB_MIC_1" that older
    # runtimes accepted is rejected as "Unsupported device identifier" since
    # the App Lab 0.12 / app-cli 0.14 update, which silently turned metal
    # detection off.
    device: str = Microphone.USB_MIC_1,
    channels: int = 1,
    mode: Literal["peak", "rms", "beep"] = "peak",
    threshold: float = 10000.0,
    on_rise: Optional[Callable[[float, float], None]] = None,
    on_fall: Optional[Callable[[float, float], None]] = None,
    min_event_interval: float = 0.2,
    min_chunks_above: int = 1,
    reject_ferrous: bool = False,
    ferrous_lockout_s: float = 1.0,
    ferrous_margin_db: float = 0.0,
    event_gap_s: float = 0.25,
    coin_min_tone_s: float = 0.2,
    iron_min_tone_s: float = 0.2,
    sleep_between_chunks: float = 0.01,
    smoothing_alpha: Optional[float] = None,
    time_fn: Optional[Callable[[], float]] = None,
    max_pending_levels: int = 2000,
    max_pending_chunks: int = 40,
    fft_size: int = 1024,
    max_pending_spectra: int = 600,
    clip_seconds: float = 30.0,
  ):
    """
    Initialize the audio monitor.

    Args:
      device: Microphone device identifier: a Microphone.USB_MIC_x
        constant, an integer index, or an explicit ALSA device name.
      channels: Number of input channels to open on the microphone.
      mode: 'peak' to compare max absolute sample, 'rms' for RMS level, or
        'beep' for how strongly the detector's beep tone is present, in dB
        (audio_spectrum.beep_line_score), which ignores motor noise.
      threshold: Numeric threshold in the same units as `mode`.
        - For 'peak', compare against max(|chunk|).
        - For 'rms', compare against sqrt(mean(chunk**2)).
      on_rise: Callback(level, timestamp) invoked once when signal crosses
        from below to above threshold.
      on_fall: Callback(level, timestamp) invoked once when signal crosses
        from above to below threshold.
      min_event_interval: Debounce in seconds between rise/fall events.
      min_chunks_above: How many chunks in a row must be above threshold
        before a rise counts. 1 rises on the first one; 2 ignores the
        detector's single-chunk blips (~125 ms on the bot) while a real
        target, which holds its tone for several chunks, still rises.
      reject_ferrous: In 'beep' mode, detect only non-ferrous targets, by
        the detector's tone over each whole sound rather than chunk by chunk
        (tone_events.ToneEventClassifier, fed every FFT frame). A coin rises
        when its sound ends and stays up for DETECTION_HOLD_S; an iron sound
        is recorded as a ferrous hit (drain_ferrous_hits) and never rises.
        min_chunks_above does not apply in this mode.
      ferrous_lockout_s: reject_ferrous only. A high-tone sound starting
        within this long after an iron sound is the iron's, not a coin.
      ferrous_margin_db: reject_ferrous only. A loud frame is high tone when
        tone_ratio_db exceeds this, low tone otherwise.
      event_gap_s: reject_ferrous only. Quiet a sound may contain before it
        counts as ended.
      coin_min_tone_s: reject_ferrous only. High tone a coin needs; shorter
        sounds are blips.
      iron_min_tone_s: reject_ferrous only. Low tone an iron sound needs to
        start the lockout.
      sleep_between_chunks: Optional sleep to yield CPU after each chunk.
        Keep small (e.g., 0.0–0.02) depending on your stream rate.
      smoothing_alpha: If provided (0 < alpha <= 1), applies simple
        exponential smoothing to the measured level prior to comparison:
          smooth = alpha*current + (1-alpha)*previous
        Useful to stabilize spiky readings in 'peak' mode.
      time_fn: Returns the current time in seconds; used for event
        timestamps, the min_event_interval debounce and last_chunk_age_s.
        Defaults to time.time. Tests pass a fake clock they advance.
      max_pending_levels: How many per-chunk (timestamp, level) readings to
        hold for drain_levels() before the oldest are dropped. Bounds memory
        when nothing is draining (the web UI chart publisher not running).
      max_pending_chunks: How many raw audio chunks to hold for
        drain_raw_chunks() while raw capture is on, before the oldest are
        dropped. 40 is ~5 s of the bot's 125 ms chunks.
      fft_size: Samples per FFT frame for the spectrogram. Bin width is
        sample_rate / fft_size.
      max_pending_spectra: Like max_pending_levels, for drain_spectra().
      clip_seconds: How much raw audio save_clip() can write.
    """
    self.device = device
    self.channels = int(channels)
    self.mode = mode
    self.threshold = float(threshold)
    self.on_rise = on_rise
    self.on_fall = on_fall
    self.min_event_interval = float(min_event_interval)
    self.min_chunks_above = max(1, int(min_chunks_above))
    self._chunks_above = 0  # consecutive chunks above threshold so far
    self.reject_ferrous = bool(reject_ferrous)
    self._ferrous_hits = collections.deque(maxlen=1000)
    self._tone_event_params = dict(
      margin_db=float(ferrous_margin_db), lockout_s=float(ferrous_lockout_s),
      gap_s=float(event_gap_s), coin_min_s=float(coin_min_tone_s),
      iron_min_s=float(iron_min_tone_s))
    self.tone_events = None  # built by _build_tone_events once fft_size is set
    self._hold_until = float("-inf")  # coin detection held up until then
    self.sleep_between_chunks = float(sleep_between_chunks)
    self.smoothing_alpha = smoothing_alpha
    self.time_fn = time_fn if time_fn is not None else time.time

    self._mic: Optional[Microphone] = None
    self._thread: Optional[threading.Thread] = None
    self._stop = threading.Event()
    self._above = False
    self._last_event_ts = 0.0
    self._last_level = None  # last computed (possibly smoothed) level
    self._last_log_ts = 0.0  # throttle for periodic DEBUG-level logging
    self._last_chunk_ts = None  # wall-clock time of the last non-empty chunk
    # Every chunk's (timestamp, level), for the web UI's live audio chart.
    # deque append/popleft are thread-safe, so the capture thread and the
    # publisher draining it need no lock.
    self._levels = collections.deque(maxlen=int(max_pending_levels))
    # Every debounced threshold crossing as (timestamp, above), drained by
    # the web UI charts to mark where a detection started and ended.
    self._transitions = collections.deque(maxlen=1000)
    # Raw mono int16 samples for the web UI's Listen button. Only filled
    # while a browser is listening (set_raw_capture), so the copy costs
    # nothing the rest of the time.
    self._raw_capture = False
    self._raw_chunks = collections.deque(maxlen=int(max_pending_chunks))
    self.sample_rate = None  # set from the mic in start()
    # Frequency view of the same audio, for the web UI spectrogram: one
    # (timestamp, dB spectrum) per chunk, drained like _levels. The
    # analyzer and the clip ring are built on the first chunk, once the
    # mic's sample rate is known.
    self.fft_size = int(fft_size)
    self.clip_seconds = float(clip_seconds)
    self.spectrum: Optional[SpectrumAnalyzer] = None
    self.ring: Optional[AudioRing] = None
    self._build_tone_events()
    self._spectra = collections.deque(maxlen=int(max_pending_spectra))

  def start(self):
    """
    Start the microphone and launch the background monitoring thread.

    Safe to call multiple times (subsequent calls are no-ops if already running).
    """
    if self._thread and self._thread.is_alive():
      return

    try:
      self._mic = Microphone(device=self.device, channels=self.channels)
      self._mic.start()
      self.sample_rate = getattr(self._mic, 'sample_rate', None)
    except Exception:
      logger.exception("Error starting audio monitor - METAL DETECTION IS OFF")
      return

    self._stop.clear()
    self._thread = threading.Thread(target=self._run, name="AudioMonitor", daemon=True)
    self._thread.start()

  def stop(self):
    """
    Signal the monitoring thread to stop and release the microphone resource.
    """
    self._stop.set()
    if self._thread:
      self._thread.join(timeout=2.0)
    self._thread = None

    if self._mic:
      try:
        self._mic.stop()
      finally:
        self._mic = None

  def set_audio_threshold(self, threshold):
    self.threshold = threshold
    if self.tone_events is not None:
      self.tone_events.threshold_db = float(threshold)

  def set_min_chunks_above(self, count):
    self.min_chunks_above = max(1, int(count))

  def set_reject_ferrous(self, reject):
    self.reject_ferrous = bool(reject)

  def configure_tone_events(self, margin_db, lockout_s, gap_s, coin_min_s, iron_min_s):
    """Retune the reject_ferrous classifier (see the constructor's args)."""
    self._tone_event_params = dict(
      margin_db=float(margin_db), lockout_s=max(0.0, float(lockout_s)),
      gap_s=max(0.0, float(gap_s)), coin_min_s=max(0.0, float(coin_min_s)),
      iron_min_s=max(0.0, float(iron_min_s)))
    self._build_tone_events()

  def _build_tone_events(self):
    """(Re)build the classifier, turning its durations into FFT frames."""
    p = self._tone_event_params
    frame_s = self.fft_size / self._analysis_rate()
    frames = lambda seconds: max(1, int(round(seconds / frame_s)))
    self.tone_events = ToneEventClassifier(
      threshold_db=self.threshold, margin_db=p["margin_db"],
      gap_frames=max(0, int(round(p["gap_s"] / frame_s))),
      min_high_frames=frames(p["coin_min_s"]), min_low_frames=frames(p["iron_min_s"]),
      lockout_s=p["lockout_s"])

  def set_min_event_interval(self, seconds):
    self.min_event_interval = max(0.0, float(seconds))

  def set_mode(self, mode):
    """Switch what the level measures. The units change with it, so the
    smoothing history and the above-threshold state start over."""
    if mode not in ("peak", "rms", "beep"):
      raise ValueError(f"Unsupported mode: {mode}")
    if mode == self.mode:
      return
    self.mode = mode
    self._last_level = None
    self._chunks_above = 0
    self._hold_until = float("-inf")
    if self.tone_events is not None:
      self.tone_events.reset()
    # Levels queued for the chart are in the old units; drop them so none
    # is plotted (or replayed) against the new mode's scale.
    self._levels.clear()
    if self._above:
      self._transitions.append((self.time_fn(), False))
    self._above = False

  def _compute_level(self, chunk: np.ndarray, power=None) -> float:
    """
    Compute the chunk level according to the selected mode, then apply
    optional exponential smoothing.

    Args:
      chunk: NumPy array of audio samples (int16/float, shape (N,) or (N,1)).
      power: The chunk's linear power spectrum from self.spectrum, which
        'beep' mode scores. None (no whole FFT frame yet) holds the
        previous level.

    Returns:
      The computed (possibly smoothed) scalar level.
    """
    if chunk.size == 0:
      return 0.0

    if chunk.ndim > 1:
      # Collapse to mono if needed
      chunk = np.asarray(chunk[:, 0])

    if self.mode == "beep":
      if power is None:
        return self._last_level if self._last_level is not None else 0.0
      level = beep_line_score(power, self.spectrum.bin_hz)
    elif self.mode == "peak":
      level = float(np.max(np.abs(chunk)))
    elif self.mode == "rms":
      # Convert to float32 to avoid overflow on int16**2
      level = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
    else:
      raise ValueError(f"Unsupported mode: {self.mode}")

    if self._last_level is None:
      self._last_level = level
    
    if self.smoothing_alpha is not None:
      a = float(self.smoothing_alpha)
      prev = self._last_level
      level = a * level + (1.0 - a) * prev

    self._last_level = level
    return level

  def _run(self):
    """
    Internal thread loop: iterates over mic.stream() chunks, computes level,
    detects threshold crossings, and fires callbacks.
    """
    assert self._mic is not None, "Microphone not initialized"
    try:
      for chunk in self._mic.stream():
        if self._stop.is_set():
          break

        # Ensure NumPy array
        audio = np.asarray(chunk)
        if audio.size == 0:
          if self.sleep_between_chunks > 0:
            time.sleep(self.sleep_between_chunks)
          continue

        now = self.time_fn()
        frame_powers = self._analyze_frequencies(audio, now)
        power = None if frame_powers is None else frame_powers.mean(axis=0)
        level = self._compute_level(audio, power)
        self._last_chunk_ts = now
        self._levels.append((now, level))
        if self._raw_capture:
          self._raw_chunks.append(_to_mono_int16(audio))

        # Periodic DEBUG log of the current level. Flip the web UI to DEBUG
        # and watch these to pick an audio_threshold value. Throttled so it
        # doesn't flood the log stream even if chunks arrive at >100Hz.
        if now - self._last_log_ts > 0.25:
          logger.debug("audio level=%.1f threshold=%.1f mode=%s above=%s",
                       level, self.threshold, self.mode, self._above)
          self._last_log_ts = now

        if self.mode == "beep" and self.reject_ferrous:
          self._detect_tone_events(frame_powers, level, now)
          if self.sleep_between_chunks > 0:
            time.sleep(self.sleep_between_chunks)
          continue

        # Debounced edge detection
        self._chunks_above = self._chunks_above + 1 if level > self.threshold else 0
        if (not self._above and self._chunks_above >= self.min_chunks_above
            and (now - self._last_event_ts) > self.min_event_interval):
          self._rise(level, now, "audio crossed ABOVE threshold: level=%.1f threshold=%.1f",
                     level, self.threshold)
        elif self._above and level <= self.threshold and (now - self._last_event_ts) > self.min_event_interval:
          self._fall(level, now, "audio fell BELOW threshold: level=%.1f threshold=%.1f",
                     level, self.threshold)

        if self.sleep_between_chunks > 0:
          time.sleep(self.sleep_between_chunks)
      if not self._stop.is_set():
        # mic.stream() returned on its own. Nobody asked it to, so the
        # device went away; nothing will read it again until a restart.
        logger.error("Microphone stream ended unexpectedly - METAL DETECTION IS OFF")
    except Exception:
      logger.exception("Audio monitor thread crashed - METAL DETECTION IS OFF")
    finally:
      # Ensure mic is stopped even if the iterator ends or errors
      try:
        if self._mic:
          self._mic.stop()
      except Exception:
        pass

  def _rise(self, level, now, message, *args):
    self._above = True
    self._last_event_ts = now
    self._transitions.append((now, True))
    logger.info(message, *args)
    if self.on_rise:
      try:
        self.on_rise(level, now)
      except Exception:
        pass

  def _fall(self, level, now, message, *args):
    self._above = False
    self._last_event_ts = now
    self._transitions.append((now, False))
    logger.info(message, *args)
    if self.on_fall:
      try:
        self.on_fall(level, now)
      except Exception:
        pass

  def _detect_tone_events(self, frame_powers, level, now):
    """reject_ferrous detection: feed each FFT frame of the chunk to the
    tone-event classifier, rise on a coin, and fall once the hold is over."""
    if frame_powers is not None:
      bin_hz = self.spectrum.bin_hz
      frame_s = self.fft_size / self._analysis_rate()
      n = len(frame_powers)
      for k, frame in enumerate(frame_powers):
        event = self.tone_events.feed(now - (n - 1 - k) * frame_s,
                                      beep_line_score(frame, bin_hz), tone_ratio_db(frame, bin_hz))
        if event is None:
          continue
        if event.kind == COIN:
          self._hold_until = now + DETECTION_HOLD_S
          logger.info("Non-ferrous target: %.2f s of sound, %d high / %d low tone frames",
                      event.end - event.start, event.high_frames, event.low_frames)
        elif event.kind == IRON:
          self._ferrous_hits.append(event.start)
          logger.info("Ferrous target ignored: %d low / %d high tone frames",
                      event.low_frames, event.high_frames)
        elif event.kind == LOCKED:
          logger.info("High tone ignored: it started within %.2f s of iron (%d high frames)",
                      self.tone_events.lockout_s, event.high_frames)
        else:
          logger.debug("Short tone ignored: %d high / %d low frames",
                       event.high_frames, event.low_frames)
    # The hold drives both edges, so a coin decided inside the debounce of
    # the previous detection's end still rises a chunk or two later.
    settled = (now - self._last_event_ts) > self.min_event_interval
    if not self._above and now < self._hold_until and settled:
      self._rise(level, now, "Metal detected (non-ferrous)")
    elif self._above and now >= self._hold_until and settled:
      self._fall(level, now, "Non-ferrous detection over")

  def is_alive(self) -> bool:
    """True while the capture thread is running.

    False means no metal detection at all: the mic failed to open, the
    stream ended, or the thread crashed. Each of those is logged once at
    ERROR, and the state machine surfaces this in the web UI.
    """
    return bool(self._thread is not None and self._thread.is_alive())

  def last_chunk_age_s(self):
    """Seconds since the last audio chunk was processed, or None if never."""
    if self._last_chunk_ts is None:
      return None
    return self.time_fn() - self._last_chunk_ts

  def is_above(self) -> bool:
    """
    Return True if the latest measured (and smoothed, if enabled) level
    is above the threshold, False otherwise.

    A dead monitor never reads as "metal": the flag freezes at whatever it
    was when the thread died, and a frozen True would send the state
    machine into BACKUP over and over.
    """
    return self._above and self.is_alive()

  def _analyze_frequencies(self, audio, now):
    """Spectrum and raw-audio ring for one chunk.

    Returns the linear power spectrum of each FFT frame the chunk completed
    (one row per frame; their mean is what 'beep' mode scores), or None if
    no whole FFT frame completed or the analysis failed. A failure
    is logged and swallowed rather than allowed to kill the capture thread:
    in 'peak' / 'rms' mode detection does not need it, and in 'beep' mode
    the level holds until the analysis recovers.
    """
    try:
      if self.spectrum is None:
        rate = self._analysis_rate()
        self.spectrum = SpectrumAnalyzer(rate, self.fft_size)
        self.ring = AudioRing(rate, self.clip_seconds)
        self._build_tone_events()  # the frame length is known now
      self.ring.append(audio)
      frame_powers = self.spectrum.process_frame_powers(audio)
      if frame_powers is not None:
        self._spectra.append((now, power_to_db(frame_powers.mean(axis=0))))
      return frame_powers
    except Exception:
      logger.exception("Audio spectrum analysis failed")
      return None

  def _analysis_rate(self):
    """The mic's sample rate, or the runtime's 16 kHz default if it did not say."""
    rate = self.sample_rate
    return int(rate) if isinstance(rate, (int, float)) and rate > 0 else DEFAULT_SAMPLE_RATE

  def drain_spectra(self):
    """Return and clear every (timestamp, dB spectrum) since the last drain.

    Spectra are numpy arrays of self.spectrum.n_bins values, bin i at
    i * self.spectrum.bin_hz.
    """
    drained = []
    while True:
      try:
        drained.append(self._spectra.popleft())
      except IndexError:
        return drained

  def spectrum_info(self):
    """What the browser needs to label the spectrogram's frequency axis."""
    rate = self.spectrum.sample_rate if self.spectrum else self._analysis_rate()
    return {
      'sample_rate': rate,
      'fft_size': self.fft_size,
      'bin_hz': rate / self.fft_size,
    }

  def save_clip(self, directory, label=None):
    """Write the last clip_seconds of raw audio to a WAV in `directory`.

    Returns (path, seconds written). Raises RuntimeError before the
    first chunk has arrived, since there is nothing to save.
    """
    if self.ring is None:
      raise RuntimeError("no detector audio captured yet")
    path = clip_path(directory, self.time_fn(), label)
    seconds = self.ring.write_wav(path)
    logger.info("Saved %.1f s of detector audio to %s", seconds, path)
    return path, seconds

  def drain_ferrous_hits(self):
    """Return and clear the timestamps of ferrous hits (low-tone runs that
    reject_ferrous kept from rising) since the last drain."""
    drained = []
    while True:
      try:
        drained.append(self._ferrous_hits.popleft())
      except IndexError:
        return drained

  def drain_transitions(self):
    """Return and clear the (timestamp, above) threshold crossings since the
    last drain: above=True where a detection started, False where it ended."""
    drained = []
    while True:
      try:
        drained.append(self._transitions.popleft())
      except IndexError:
        return drained

  def drain_levels(self):
    """Return and clear every (timestamp, level) recorded since the last drain.

    One entry per chunk, in arrival order, with the same (possibly smoothed)
    level the threshold is compared against. Timestamps come from time_fn.
    """
    drained = []
    while True:
      try:
        drained.append(self._levels.popleft())
      except IndexError:
        return drained

  def set_raw_capture(self, enabled):
    """Start or stop keeping raw audio chunks for drain_raw_chunks().

    Turning it off drops whatever is still queued, so the next listener
    starts from live audio instead of a stale backlog.
    """
    self._raw_capture = bool(enabled)
    if not self._raw_capture:
      self._raw_chunks.clear()

  def drain_raw_chunks(self):
    """Return and clear the raw chunks captured since the last drain.

    Each is a 1-D int16 array of mono samples at `sample_rate`, in arrival
    order. Empty unless set_raw_capture(True) was called.
    """
    drained = []
    while True:
      try:
        drained.append(self._raw_chunks.popleft())
      except IndexError:
        return drained

  def last_level(self) -> float:
    """
    Return the most recently computed (possibly smoothed) level value.
    """
    return self._last_level

  def __enter__(self):
    """
    Context manager entry: starts monitoring automatically.
    """
    self.start()
    return self

  def __exit__(self, exc_type, exc, tb):
    """
    Context manager exit: stops monitoring and releases the microphone.
    """
    self.stop()
