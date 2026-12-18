"""Frequency analysis of the metal-detector audio, for the web UI spectrogram.

AudioMonitor's threshold test only looks at loudness (the biggest sample in
each chunk), so motor noise and a detector beep of the same loudness look
identical to it. This module splits the audio into frequencies so the beep's
tone can be found and told apart from the motors:

  SpectrumAnalyzer  turns the mic's chunks into one power spectrum per chunk
                    (Hann-windowed FFT frames, averaged), in dB.
  AudioRing         keeps the last few seconds of raw samples, so a clip
                    can be saved as a WAV for offline analysis after the
                    beep has already happened.

Spectra are sent to the browser quantized to one byte per frequency bin
(see quantize_db), base64-encoded.
"""
import base64
import collections
import os
import re
import threading
import time
import wave

import numpy as np

# 1024 samples at 16 kHz is a 64 ms frame with 15.6 Hz bins: fine enough to
# name a beep's pitch, short enough that a beep fills several frames.
DEFAULT_FFT_SIZE = 1024

# Byte range of a quantized spectrum: DB_FLOOR maps to 0, DB_CEIL to 255.
# dB is relative to a full-scale int16 sine (0 dB = clipping).
DB_FLOOR = -120.0
DB_CEIL = 0.0

INT16_FULL_SCALE = 32768.0

# The detector's beep, as the bot's mic hears it: a pulsed tone whose energy
# sits on these lines (measured 2026-12-09 from a motors-off coin beep,
# python/audio_clips/detector-20261209-213258.wav on the bot). Two of its
# lines are left out: 961 Hz, for sitting 150 Hz from the ~1.1 kHz tone the
# drive motors put on the input, and 281 Hz, whose +/-310 Hz neighbourhood
# runs off the bottom of the spectrum. The always-on whines at ~2.57, 2.74,
# 7.88 and 7.96 kHz are clear of every line kept.
# 2190 Hz is left out too: the replacement USB audio adapter (Plugable, fitted
# 2026-12-11 in the field) has an always-on whine at ~2156-2171 Hz that lands
# in that line's bins and scored ~29 dB with no target, so the mean score sat
# at ~20 dB and fired constantly. Replaying the 2026-12-09 coin and iron clips
# without it changes no coin score by more than 0.6 dB.
BEEP_LINES_HZ = (1640.0, 2871.0, 3551.0, 4787.0, 5469.0, 6703.0, 7383.0)
# Those lines are the detector's high (non-ferrous) tone: a ~957 Hz square
# wave, its odd harmonics folded back below 8 kHz. Over iron it plays a low
# tone instead, a ~502 Hz square wave whose lines are these (measured
# 2026-12-09 from a ferrous object waved under the coil,
# python/audio_clips/detector-20261209-220347.wav on the bot). Left out:
# 2510 Hz, beside the always-on ~2.57 kHz whine, and 3514 Hz, whose bins
# overlap the high tone's 3551 Hz line.
FERROUS_LINES_HZ = (502.0, 1506.0, 4518.0, 5522.0, 6526.0, 7530.0)
# A line's own bins span +/-1 bin; its local floor is the median of the bins
# from 4 to 20 bins away on either side (about 60-310 Hz at 15.6 Hz bins).
_LINE_HALF_WIDTH = 1
_FLOOR_GAP = 4
_FLOOR_REACH = 20


def to_mono(chunk):
  """First channel of a (N,) or (N, channels) chunk, as a 1-D array."""
  audio = np.asarray(chunk)
  if audio.ndim > 1:
    audio = audio[:, 0]
  return audio


class SpectrumAnalyzer:
  """Turns a stream of audio chunks into one power spectrum per chunk.

  Chunks need not be a multiple of fft_size: samples left over after the
  last whole frame carry into the next chunk, so no audio is dropped and
  the frame length (and therefore the frequency of each bin) never
  depends on how the mic happens to chunk its reads.
  """

  def __init__(self, sample_rate, fft_size=DEFAULT_FFT_SIZE):
    self.sample_rate = int(sample_rate)
    self.fft_size = int(fft_size)
    self._window = np.hanning(self.fft_size).astype(np.float64)
    # Scales |rfft|^2 so a full-scale sine reads 0 dB whatever the window
    # and frame size: a sine of amplitude A peaks at A * sum(window) / 2.
    self._norm = (INT16_FULL_SCALE * self._window.sum() / 2.0) ** 2
    self._carry = np.zeros(0, dtype=np.float64)

  @property
  def bin_hz(self):
    """Width of one frequency bin, in Hz."""
    return self.sample_rate / self.fft_size

  @property
  def n_bins(self):
    return self.fft_size // 2 + 1

  def frequencies(self):
    """Centre frequency of each bin, in Hz."""
    return np.fft.rfftfreq(self.fft_size, d=1.0 / self.sample_rate)

  def process(self, chunk):
    """Feed one chunk; return its spectrum in dB, or None if no frame completed.

    The spectrum is the mean power over every whole frame available, so a
    long chunk still yields a single row. A chunk shorter than one frame
    returns None and its samples wait for the next chunk.
    """
    power = self.process_power(chunk)
    return None if power is None else power_to_db(power)

  def process_power(self, chunk):
    """Like process(), but the mean power as a linear fraction of full scale."""
    frames = self.process_frame_powers(chunk)
    return None if frames is None else frames.mean(axis=0)

  def process_frame_powers(self, chunk):
    """Feed one chunk; return each whole frame's power spectrum (one row per
    frame, linear, as a fraction of full scale), or None if none completed."""
    samples = to_mono(chunk).astype(np.float64)
    if self._carry.size:
      samples = np.concatenate([self._carry, samples])
    n_frames = samples.size // self.fft_size
    if n_frames == 0:
      self._carry = samples
      return None
    used = n_frames * self.fft_size
    self._carry = samples[used:]
    frames = samples[:used].reshape(n_frames, self.fft_size)
    # Remove each frame's DC offset so a biased mic does not paint bin 0.
    frames = frames - frames.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(frames * self._window, axis=1)) ** 2
    return power / self._norm


def power_to_db(power):
  return 10.0 * np.log10(np.maximum(power, 1e-20))


def beep_line_score(power, bin_hz, lines=BEEP_LINES_HZ):
  """How strongly the detector's beep is present in one power spectrum, in dB.

  For each beep line: mean power in the line's bins over the median power of
  its neighbourhood, averaged across lines. Motor noise that raises the whole
  floor lifts a line and its neighbourhood together and scores ~0 dB; the
  beep lifts only its lines. Measured per 125 ms chunk on 2026-12-09: quiet
  and motors-only stayed under 3.5 dB, a beep with the motors off reached
  45 dB, and a beep with the motors running reached 19 dB.
  """
  power = np.asarray(power, dtype=np.float64)
  ratios = []
  for hz in lines:
    c = int(round(hz / bin_hz))
    lo, hi = c - _FLOOR_REACH, c + _FLOOR_REACH + 1
    if lo < 1 or hi > power.size:
      continue
    on = power[c - _LINE_HALF_WIDTH:c + _LINE_HALF_WIDTH + 1].mean()
    floor = np.median(np.r_[power[lo:c - _FLOOR_GAP + 1], power[c + _FLOOR_GAP:hi]])
    ratios.append(on / max(floor, 1e-20))
  if not ratios:
    return 0.0
  return float(10.0 * np.log10(np.mean(ratios)))


def _line_power(power, bin_hz, lines):
  return float(np.mean([power[int(round(hz / bin_hz)) - _LINE_HALF_WIDTH:
                              int(round(hz / bin_hz)) + _LINE_HALF_WIDTH + 1].mean()
                        for hz in lines]))


def tone_ratio_db(power, bin_hz, high=BEEP_LINES_HZ, low=FERROUS_LINES_HZ):
  """How much stronger the detector's high (non-ferrous) tone is than its low
  (ferrous) tone in one power spectrum, in dB: mean power on the high tone's
  lines over mean power on the low tone's. Positive is non-ferrous.

  Measured per 125 ms chunk on 2026-12-09 (chunks with a beep score over
  7 dB): a US quarter +11 to +37 dB, coin beeps under running motors +7 to
  +41, a ferrous object mostly -4 to -25 - with a single high-tone chunk
  at the end of some passes, the detector's iron "low-high" grunt.
  """
  power = np.asarray(power, dtype=np.float64)
  return float(10.0 * np.log10(max(_line_power(power, bin_hz, high), 1e-20)
                               / max(_line_power(power, bin_hz, low), 1e-20)))


def quantize_db(spectrum_db, floor=DB_FLOOR, ceil=DB_CEIL):
  """Map a dB spectrum onto 0..255 (floor..ceil), clipping outside it."""
  scaled = (np.asarray(spectrum_db, dtype=np.float64) - floor) * (255.0 / (ceil - floor))
  return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def encode_spectrum(spectrum_db, floor=DB_FLOOR, ceil=DB_CEIL):
  """A dB spectrum as base64 of its quantized bytes: the wire format."""
  return base64.b64encode(quantize_db(spectrum_db, floor, ceil).tobytes()).decode('ascii')


def decode_spectrum(encoded, floor=DB_FLOOR, ceil=DB_CEIL):
  """Inverse of encode_spectrum, to within one quantization step."""
  raw = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8).astype(np.float64)
  return floor + raw * ((ceil - floor) / 255.0)


class AudioRing:
  """The last `seconds` of mono int16 audio, for saving clips after the fact."""

  def __init__(self, sample_rate, seconds=30.0):
    self.sample_rate = int(sample_rate)
    self.capacity = max(1, int(self.sample_rate * float(seconds)))
    self._chunks = collections.deque()
    self._size = 0
    # The capture thread appends while a web UI handler snapshots.
    self._lock = threading.Lock()

  def append(self, chunk):
    samples = np.asarray(to_mono(chunk), dtype=np.int16).copy()
    if samples.size == 0:
      return
    with self._lock:
      self._chunks.append(samples)
      self._size += samples.size
      while self._size - self._chunks[0].size >= self.capacity:
        self._size -= self._chunks.popleft().size

  def snapshot(self):
    """Everything held, oldest first, trimmed to at most `capacity` samples."""
    with self._lock:
      if not self._chunks:
        return np.zeros(0, dtype=np.int16)
      samples = np.concatenate(list(self._chunks))
    return samples[-self.capacity:]

  def write_wav(self, path):
    """Write the held audio to a mono 16-bit WAV; return its length in seconds."""
    samples = self.snapshot()
    with wave.open(path, 'wb') as wav:
      wav.setnchannels(1)
      wav.setsampwidth(2)
      wav.setframerate(self.sample_rate)
      wav.writeframes(samples.astype('<i2').tobytes())
    return samples.size / self.sample_rate


def clip_path(directory, now=None, label=None):
  """Timestamped WAV path inside `directory` (created if missing)."""
  os.makedirs(directory, exist_ok=True)
  stamp = time.strftime('%Y%m%d-%H%M%S', time.localtime(now))
  # The label comes from the web UI: keep it to filename-safe characters.
  label = re.sub(r'[^A-Za-z0-9_-]+', '-', label or '').strip('-')[:40]
  suffix = f"-{label}" if label else ""
  return os.path.join(directory, f"detector-{stamp}{suffix}.wav")
