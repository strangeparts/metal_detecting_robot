"""Raw metal-detector audio streamed to the web UI, for the Listen button.

The level chart shows how loud the detector input is; this lets you hear
it, so motor interference can be told apart from a real beep by ear.

A browser tab sends on_set_audio_listen {enabled: true} to subscribe. While
at least one tab is subscribed, the AudioMonitor keeps a copy of every raw
chunk it reads, and this publisher drains them and sends them to each
subscribed tab as on_audio_stream:

  rate  sample rate in Hz (16000 on the bot)
  pcm   base64 of the samples as little-endian int16, mono

The web UI's WebUI.send_message takes JSON-serializable payloads, hence
base64 rather than a binary attachment. At 16 kHz that is ~43 KB/s per
listening tab, and nothing at all when no one is listening.
"""
import base64
import logging
import threading

import numpy as np

logger = logging.getLogger(__name__)

# The bot's mic hands over 125 ms chunks; draining at 20 Hz adds at most
# 50 ms on top of that.
PUBLISH_INTERVAL_S = 0.05
DEFAULT_SAMPLE_RATE = 16000


def encode_pcm(chunks):
  """Concatenate int16 chunks and base64 them as little-endian bytes."""
  samples = np.concatenate([np.asarray(c, dtype=np.int16).ravel() for c in chunks])
  return base64.b64encode(samples.astype('<i2').tobytes()).decode('ascii')


class AudioStream:
  """Sends raw detector audio to the web UI tabs that asked for it."""

  def __init__(self, audio_monitor, web_server, interval_s=PUBLISH_INTERVAL_S):
    """
    Args:
      audio_monitor: AudioMonitor (or fake) with set_raw_capture(),
        drain_raw_chunks() and a `sample_rate` attribute.
      web_server: WebServer; audio goes out through send_audio_stream().
      interval_s: How often the publisher thread drains and sends.
    """
    self.audio_monitor = audio_monitor
    self.web_server = web_server
    self.interval_s = float(interval_s)
    self._listeners = set()
    self._lock = threading.Lock()
    self._stop = threading.Event()
    self._thread = None

  @property
  def listener_count(self):
    with self._lock:
      return len(self._listeners)

  def set_listening(self, sid, enabled):
    """Subscribe or unsubscribe one web client. Runs on a web server thread.

    Raw capture follows the subscriber set: on with the first listener, off
    (and its backlog dropped) with the last.
    """
    with self._lock:
      before = set(self._listeners)
      if enabled:
        self._listeners.add(sid)
      else:
        self._listeners.discard(sid)
      changed = self._listeners != before
      count = len(self._listeners)
      if bool(self._listeners) != bool(before):
        self.audio_monitor.set_raw_capture(bool(self._listeners))
    # Every disconnect reports Listen off; only log the ones that were
    # actually listening (and a repeat Listen on is not news either).
    if changed:
      logger.info("Audio listen %s for %s (%d listening)", "on" if enabled else "off", sid, count)

  def start(self):
    if self._thread and self._thread.is_alive():
      return
    self._stop.clear()
    self._thread = threading.Thread(target=self._run, name="AudioStream", daemon=True)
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
        # Listening only: a failure here must never touch detection, and
        # the next interval gets another go.
        logger.exception("Audio stream publish failed")

  def publish_once(self):
    """Drain the captured chunks and send them to every listening tab."""
    chunks = self.audio_monitor.drain_raw_chunks()
    if not chunks:
      return
    with self._lock:
      listeners = list(self._listeners)
    if not listeners:
      return
    rate = getattr(self.audio_monitor, 'sample_rate', None) or DEFAULT_SAMPLE_RATE
    payload = {'rate': int(rate), 'pcm': encode_pcm(chunks)}
    for sid in listeners:
      self.web_server.send_audio_stream(payload, sid)
