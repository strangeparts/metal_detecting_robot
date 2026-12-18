"""Unit tests for audio_spectrum: the spectrogram's FFT, wire format and clip ring."""
import os
import tempfile
import unittest
import wave

import numpy as np

from audio_spectrum import (BEEP_LINES_HZ, FERROUS_LINES_HZ, tone_ratio_db, DB_CEIL, DB_FLOOR, AudioRing, SpectrumAnalyzer,
                            beep_line_score, clip_path, decode_spectrum, encode_spectrum,
                            power_to_db, quantize_db)


def sine(freq, n, rate, amplitude=32767.0):
  return (amplitude * np.sin(2 * np.pi * freq * np.arange(n) / rate)).astype(np.int16)


class SpectrumAnalyzerTest(unittest.TestCase):

  def test_full_scale_sine_reads_0_db_at_its_own_bin(self):
    analyzer = SpectrumAnalyzer(16000, fft_size=1024)
    spectrum = analyzer.process(sine(1000.0, 4096, 16000))
    self.assertEqual(spectrum.size, analyzer.n_bins)
    self.assertEqual(analyzer.frequencies()[int(np.argmax(spectrum))], 1000.0)
    self.assertAlmostEqual(spectrum.max(), 0.0, places=1)
    # A tone 20 dB down reads 20 dB down.
    quieter = SpectrumAnalyzer(16000, fft_size=1024).process(sine(1000.0, 4096, 16000, 3276.7))
    self.assertAlmostEqual(quieter.max(), -20.0, places=1)

  def test_short_chunks_carry_into_the_next(self):
    """A chunk shorter than a frame yields nothing until enough audio arrives;
    no samples are dropped along the way."""
    analyzer = SpectrumAnalyzer(8000, fft_size=256)
    tone = sine(500.0, 300, 8000)
    self.assertIsNone(analyzer.process(tone[:200]))
    spectrum = analyzer.process(tone[200:])  # 300 total: one frame, 44 carried
    self.assertIsNotNone(spectrum)
    self.assertEqual(analyzer._carry.size, 44)
    self.assertEqual(analyzer.frequencies()[int(np.argmax(spectrum))], 500.0)
    self.assertEqual(analyzer.bin_hz, 31.25)

  def test_stereo_uses_the_first_channel_and_silence_is_finite(self):
    analyzer = SpectrumAnalyzer(8000, fft_size=256)
    stereo = np.stack([sine(1000.0, 256, 8000), np.zeros(256, dtype=np.int16)], axis=1)
    self.assertEqual(analyzer.frequencies()[int(np.argmax(analyzer.process(stereo)))], 1000.0)
    silence = analyzer.process(np.zeros(256, dtype=np.int16))
    self.assertTrue(np.all(np.isfinite(silence)))


class ToneRatioTest(unittest.TestCase):
  """High (non-ferrous) tone vs low (ferrous) tone."""

  RATE = 16000

  def ratio(self, audio):
    analyzer = SpectrumAnalyzer(self.RATE, fft_size=1024)
    return tone_ratio_db(analyzer.process_power(audio), analyzer.bin_hz)

  def tone(self, lines, amplitude=1500.0):
    t = np.arange(2048) / self.RATE
    return sum(amplitude * np.sin(2 * np.pi * hz * t) for hz in lines)

  def test_the_high_tone_is_positive_and_the_low_tone_negative(self):
    noise = np.random.default_rng(1).normal(0.0, 300.0, 2048)
    self.assertGreater(self.ratio(self.tone(BEEP_LINES_HZ) + noise), 20.0)
    self.assertLess(self.ratio(self.tone(FERROUS_LINES_HZ) + noise), -20.0)

  def test_the_stronger_tone_wins(self):
    """Over iron the high tone's lines light up too; the low tone is stronger."""
    mixed = self.tone(BEEP_LINES_HZ, 300.0) + self.tone(FERROUS_LINES_HZ, 3000.0)
    self.assertLess(self.ratio(mixed), -10.0)

  def test_silence_is_neutral(self):
    self.assertEqual(self.ratio(np.zeros(2048)), 0.0)


class BeepLineScoreTest(unittest.TestCase):
  """The detection score: the beep's lines over their local floor."""

  RATE = 16000

  def score(self, audio):
    analyzer = SpectrumAnalyzer(self.RATE, fft_size=1024)
    return beep_line_score(analyzer.process_power(audio), analyzer.bin_hz)

  def noise(self, n, sigma=300.0, seed=1):
    return np.random.default_rng(seed).normal(0.0, sigma, n)

  def test_beep_lines_score_high(self):
    t = np.arange(2048) / self.RATE
    beep = sum(1500.0 * np.sin(2 * np.pi * hz * t) for hz in BEEP_LINES_HZ)
    self.assertGreater(self.score(beep + self.noise(2048)), 30.0)

  def test_broadband_noise_and_the_motor_tone_score_near_zero(self):
    """Loudness that is not the beep: hiss at any level, and the motors'
    ~1.1 kHz tone, however loud."""
    t = np.arange(2048) / self.RATE
    self.assertLess(abs(self.score(self.noise(2048))), 3.0)
    self.assertLess(abs(self.score(self.noise(2048, sigma=5000.0))), 3.0)
    motor = 12000.0 * np.sin(2 * np.pi * 1110.0 * t)
    self.assertLess(self.score(motor + self.noise(2048, sigma=2000.0)), 3.0)

  def test_lines_without_a_full_neighbourhood_are_skipped(self):
    power = np.ones(64)
    self.assertEqual(beep_line_score(power, 125.0, lines=(125.0, 7900.0)), 0.0)
    power[40] = 1000.0
    self.assertAlmostEqual(beep_line_score(power, 125.0, lines=(125.0, 5000.0)),
                           10 * np.log10(1002.0 / 3), places=6)

  def test_process_is_process_power_in_db(self):
    tone = sine(1000.0, 2048, self.RATE)
    a, b = SpectrumAnalyzer(self.RATE), SpectrumAnalyzer(self.RATE)
    np.testing.assert_allclose(a.process(tone), power_to_db(b.process_power(tone)))
    self.assertIsNone(a.process_power(tone[:100]))


class WireFormatTest(unittest.TestCase):

  def test_round_trip_within_one_step_and_clipped_to_range(self):
    spectrum = np.array([-200.0, DB_FLOOR, -60.0, -3.3, DB_CEIL, 12.0])
    self.assertEqual(list(quantize_db(spectrum)), [0, 0, 128, 248, 255, 255])
    decoded = decode_spectrum(encode_spectrum(spectrum))
    step = (DB_CEIL - DB_FLOOR) / 255
    np.testing.assert_allclose(decoded, np.clip(spectrum, DB_FLOOR, DB_CEIL), atol=step / 2 + 1e-9)


class AudioRingTest(unittest.TestCase):

  def test_keeps_only_the_newest_capacity_samples(self):
    ring = AudioRing(10, seconds=1.0)  # 10 samples
    self.assertEqual(ring.snapshot().size, 0)
    for start in range(0, 25, 5):
      ring.append(np.arange(start, start + 5, dtype=np.int16))
    ring.append(np.zeros(0, dtype=np.int16))
    self.assertEqual(list(ring.snapshot()), list(range(15, 25)))

  def test_write_wav(self):
    ring = AudioRing(8000, seconds=1.0)
    ring.append(np.array([1, -2, 3], dtype=np.int16))
    with tempfile.TemporaryDirectory() as d:
      path = os.path.join(d, 'x.wav')
      self.assertAlmostEqual(ring.write_wav(path), 3 / 8000)
      with wave.open(path) as wav:
        self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 8000))
        self.assertEqual(list(np.frombuffer(wav.readframes(3), dtype='<i2')), [1, -2, 3])


class ClipPathTest(unittest.TestCase):

  def test_label_is_made_filename_safe(self):
    with tempfile.TemporaryDirectory() as d:
      target = os.path.join(d, 'clips')
      path = clip_path(target, now=0, label='../motors on!')
      self.assertTrue(os.path.isdir(target))
      self.assertEqual(os.path.dirname(path), target)
      self.assertTrue(os.path.basename(path).endswith('-motors-on.wav'))
      self.assertTrue(clip_path(target, now=0).endswith('.wav'))
      self.assertNotIn('--', os.path.basename(clip_path(target, now=0, label='///')))


if __name__ == '__main__':
  unittest.main()
