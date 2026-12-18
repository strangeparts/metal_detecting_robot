"""Live metal-detector audio levels for the web UI's audio chart.

The position telemetry carries one audio level per control tick, which is a
single chunk sampled at 1-5 Hz: a short detector beep lands between samples
and never shows up. This publisher instead drains every chunk level the
AudioMonitor recorded, keeps the loudest reading in each BIN_S slot so a beep
survives the binning, and pushes those bins to the browser on its own thread,
so it keeps flowing while a driver has the control loop busy.

Each bin goes out as [t, level, threshold, flags]:
  t          AudioMonitor timestamp (wall clock, seconds). The browser plots
             against the newest t it has, so bot/browser clock skew is moot.
  level      the loudest chunk level in the bin, in AudioMonitor units (the
             same value compared against audio_threshold).
  threshold  audio_threshold at the time, so a change mid-window plots as a
             step instead of rewriting history.
  flags      FLAG_* bits describing what the robot was doing, so the chart
             can show whether a hit would have counted and when the vacuum ran.

Alongside the bins go `transitions`, the detector's debounced threshold
crossings as [t, 1] (a detection started) and [t, 0] (it ended), so the
charts can mark each detection exactly where the robot registered it, and
`ferrous`, the times the detector played its low (iron) tone and the robot
ignored it (AudioMonitor reject_ferrous).

The last HISTORY_S seconds are kept and sent to each browser tab as it
connects, so a phone that reloads mid-test does not start from a blank chart.

The same thread also forwards the monitor's per-chunk spectra for the
spectrogram, as on_audio_spectrum rows of [t, spectrum], where spectrum is
the base64 of one byte per frequency bin (audio_spectrum.encode_spectrum:
DB_FLOOR..DB_CEIL mapped to 0..255). The last SPECTRUM_HISTORY_S seconds
replay on connect; it is a shorter replay than the levels' because each row
is ~700 bytes rather than ~30.
"""
import collections
import math
import logging
import threading

from audio_spectrum import DB_CEIL, DB_FLOOR, encode_spectrum

logger = logging.getLogger(__name__)

BIN_S = 0.05
PUBLISH_INTERVAL_S = 0.1
HISTORY_S = 180.0
SPECTRUM_HISTORY_S = 30.0
# Upper bound on spectrum rows kept for replay, whatever the chunk rate.
SPECTRUM_HISTORY_ROWS = 2000

# SCANNING with the detector live: a level above threshold starts a search.
FLAG_ARMED = 1
# The vacuum relay is on.
FLAG_VACUUM = 2
# In the BACKUP / WAGGLE / CREEP search sequence.
FLAG_SEARCHING = 4
# SCANNING, but inside detection_cooldown_s after a search: hits are ignored.
FLAG_COOLDOWN = 8


def status_flags(status):
  """Pack a status dict (see StateMachine._audio_status) into FLAG_* bits."""
  flags = 0
  if status.get('armed'):
    flags |= FLAG_ARMED
  if status.get('vacuum_on'):
    flags |= FLAG_VACUUM
  if status.get('searching'):
    flags |= FLAG_SEARCHING
  if status.get('cooldown'):
    flags |= FLAG_COOLDOWN
  return flags


def bin_levels(levels, bin_s):
  """Collapse (t, level) readings to one (t, max level) per bin_s slot.

  `levels` is in time order. The bin's t is the start of its slot. A slot
  split across two drains comes out as two bins with the same t, which the
  chart draws as a vertical segment - harmless.
  """
  bins = []
  current_key = None
  current_max = None
  for t, level in levels:
    if level is None:
      continue
    # round() first: 100.0 / 0.05 is 1999.9999..., which floors into the
    # previous bin.
    key = math.floor(round(t / bin_s, 6))
    if key != current_key:
      if current_key is not None:
        bins.append((current_key * bin_s, current_max))
      current_key = key
      current_max = level
    elif level > current_max:
      current_max = level
  if current_key is not None:
    bins.append((current_key * bin_s, current_max))
  return bins


class AudioTelemetry:
  """Drains AudioMonitor levels and streams them to the web UI."""

  def __init__(self, audio_monitor, web_server, status_fn,
               bin_s=BIN_S, interval_s=PUBLISH_INTERVAL_S, history_s=HISTORY_S):
    """
    Args:
      audio_monitor: AudioMonitor (or fake) with drain_levels(), is_above()
        and a `threshold` attribute.
      web_server: WebServer; bins go out through send_audio_levels().
      status_fn: Returns the robot's status dict (state, armed, searching,
        cooldown, vacuum_on). Called from this publisher's thread.
      bin_s: Width of one chart bin, seconds.
      interval_s: How often the publisher thread drains and sends.
      history_s: How much history to keep for newly connected clients.
    """
    self.audio_monitor = audio_monitor
    self.web_server = web_server
    self.status_fn = status_fn
    self.bin_s = float(bin_s)
    self.interval_s = float(interval_s)
    self._history = collections.deque(maxlen=max(1, int(history_s / self.bin_s)))
    self._spectrum_history = collections.deque(maxlen=SPECTRUM_HISTORY_ROWS)
    self._history_lock = threading.Lock()
    self._history_mode = None
    self._transition_history = collections.deque(maxlen=1000)
    self._ferrous_history = collections.deque(maxlen=1000)
    self.history_s = float(history_s)
    self._stop = threading.Event()
    self._thread = None

  def start(self):
    if self._thread and self._thread.is_alive():
      return
    self._stop.clear()
    self._thread = threading.Thread(target=self._run, name="AudioTelemetry", daemon=True)
    self._thread.start()

  def stop(self):
    self._stop.set()
    if self._thread:
      self._thread.join(timeout=2.0)
    self._thread = None

  def _run(self):
    while not self._stop.wait(self.interval_s):
      try:
        self.publish_once()
      except Exception:
        # Display only: a failure here must never touch detection, and the
        # next interval gets another go.
        logger.exception("Audio telemetry publish failed")

  def _status(self):
    status = self.status_fn() or {}
    return status, status_flags(status)

  def publish_once(self):
    """Drain the monitor's new levels and broadcast them as bins.

    Sends nothing when no chunk (and no threshold crossing) arrived since
    the last call: the browser reads the silence as "no audio data", which
    is what it is.
    """
    self._publish_spectra()
    levels = self.audio_monitor.drain_levels()
    transitions = [[round(t, 3), 1 if above else 0]
                   for t, above in self.audio_monitor.drain_transitions()]
    ferrous = [round(t, 3) for t in self.audio_monitor.drain_ferrous_hits()]
    bins = bin_levels(levels, self.bin_s)
    if not bins and not transitions and not ferrous:
      return
    status, flags = self._status()
    threshold = float(self.audio_monitor.threshold)
    rows = [[round(t, 3), round(float(level), 1), round(threshold, 1), flags]
            for t, level in bins]
    mode = getattr(self.audio_monitor, 'mode', None)
    with self._history_lock:
      if mode != self._history_mode:
        # A detection-mode switch changes what level and threshold measure;
        # replaying the old rows would plot loudness on a dB chart.
        self._history.clear()
        self._history_mode = mode
      self._history.extend(rows)
      self._transition_history.extend(transitions)
      self._ferrous_history.extend(ferrous)
      newest = max([r[0] for r in rows[-1:]] + [t[0] for t in transitions[-1:]] + ferrous[-1:])
      while self._transition_history and self._transition_history[0][0] < newest - self.history_s:
        self._transition_history.popleft()
      while self._ferrous_history and self._ferrous_history[0] < newest - self.history_s:
        self._ferrous_history.popleft()
    self.web_server.send_audio_levels(self._payload(rows, status, history=False,
                                                    transitions=transitions, ferrous=ferrous))

  def _publish_spectra(self):
    spectra = self.audio_monitor.drain_spectra()
    if not spectra:
      return
    rows = [[round(t, 3), encode_spectrum(spectrum)] for t, spectrum in spectra]
    with self._history_lock:
      self._spectrum_history.extend(rows)
      cutoff = rows[-1][0] - SPECTRUM_HISTORY_S
      while self._spectrum_history and self._spectrum_history[0][0] < cutoff:
        self._spectrum_history.popleft()
    self.web_server.send_audio_spectrum(self._spectrum_payload(rows, history=False))

  def send_history(self, sid=None):
    """Send the retained history to one client (the connect-time resync)."""
    with self._history_lock:
      rows = list(self._history)
      transitions = list(self._transition_history)
      ferrous = list(self._ferrous_history)
      spectrum_rows = list(self._spectrum_history)
    status, _ = self._status()
    self.web_server.send_audio_levels(self._payload(rows, status, history=True,
                                                    transitions=transitions, ferrous=ferrous), sid)
    self.web_server.send_audio_spectrum(self._spectrum_payload(spectrum_rows, history=True), sid)

  def _spectrum_payload(self, rows, history):
    payload = dict(self.audio_monitor.spectrum_info())
    payload.update({
      'rows': rows,
      'db_floor': DB_FLOOR,
      'db_ceil': DB_CEIL,
      'history': history,
    })
    return payload

  def _payload(self, rows, status, history, transitions=(), ferrous=()):
    return {
      'bins': rows,
      'transitions': list(transitions),
      'ferrous': list(ferrous),
      'bin_s': self.bin_s,
      'history': history,
      'above': bool(self.audio_monitor.is_above()),
      'state': status.get('state'),
      # What `level` and `threshold` measure: 'beep' (dB the beep's lines
      # stand out) or 'peak' / 'rms' (loudness), so the chart can scale.
      'mode': getattr(self.audio_monitor, 'mode', None),
    }
