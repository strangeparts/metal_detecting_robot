"""Unit tests for AudioTelemetry, the web UI audio chart feed."""
import os
import random
import sys
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "dev"), HERE):
  if path not in sys.path:
    sys.path.insert(0, path)

import numpy as np

from audio_spectrum import DB_CEIL, DB_FLOOR, decode_spectrum
from audio_telemetry import (FLAG_ARMED, FLAG_COOLDOWN, FLAG_SEARCHING, FLAG_VACUUM,
                             SPECTRUM_HISTORY_S, AudioTelemetry, bin_levels, status_flags)
from fakes import FakeAudioMonitor


class ScriptedMonitor:
  """AudioMonitor stand-in whose drained levels the test sets directly."""

  def __init__(self, threshold=5000.0):
    self.threshold = threshold
    self.pending = []
    self.pending_spectra = []
    self.pending_transitions = []
    self.pending_ferrous = []
    self.above = False

  def drain_transitions(self):
    transitions, self.pending_transitions = self.pending_transitions, []
    return transitions

  def drain_ferrous_hits(self):
    hits, self.pending_ferrous = self.pending_ferrous, []
    return hits

  def drain_levels(self):
    levels, self.pending = self.pending, []
    return levels

  def drain_spectra(self):
    spectra, self.pending_spectra = self.pending_spectra, []
    return spectra

  def spectrum_info(self):
    return {'sample_rate': 16000, 'fft_size': 1024, 'bin_hz': 15.625}

  def is_above(self):
    return self.above


class RecordingWebServer:
  def __init__(self):
    self.sent = []
    self.spectra_sent = []

  def send_audio_levels(self, data, sid=None):
    self.sent.append((data, sid))

  def send_audio_spectrum(self, data, sid=None):
    self.spectra_sent.append((data, sid))


SCANNING = {'state': 'SCANNING', 'armed': True, 'cooldown': False,
            'searching': False, 'vacuum_on': False}


class BinLevelsTest(unittest.TestCase):

  def test_keeps_the_loudest_reading_in_each_bin(self):
    """A beep shorter than a bin must survive: max, not mean or last."""
    levels = [(10.00, 100), (10.02, 9000), (10.04, 200),  # bin 10.00
              (10.06, 300), (10.08, 250),                  # bin 10.05
              (10.21, 50)]                                 # bin 10.20, gap before
    bins = bin_levels(levels, 0.05)
    self.assertEqual([round(t, 2) for t, _ in bins], [10.0, 10.05, 10.2])
    self.assertEqual([level for _, level in bins], [9000, 300, 50])

  def test_empty_and_none_levels(self):
    self.assertEqual(bin_levels([], 0.05), [])
    self.assertEqual(bin_levels([(1.0, None)], 0.05), [])


class StatusFlagsTest(unittest.TestCase):

  def test_each_status_maps_to_its_own_bit(self):
    self.assertEqual(status_flags({}), 0)
    self.assertEqual(status_flags({'armed': True}), FLAG_ARMED)
    self.assertEqual(status_flags({'vacuum_on': True}), FLAG_VACUUM)
    self.assertEqual(status_flags({'searching': True}), FLAG_SEARCHING)
    self.assertEqual(status_flags({'cooldown': True}), FLAG_COOLDOWN)
    self.assertEqual(status_flags({'searching': True, 'vacuum_on': True}),
                     FLAG_SEARCHING | FLAG_VACUUM)


class AudioTelemetryTest(unittest.TestCase):

  def setUp(self):
    self.monitor = ScriptedMonitor()
    self.web = RecordingWebServer()
    self.status = dict(SCANNING)
    self.telemetry = AudioTelemetry(self.monitor, self.web, lambda: self.status,
                                    bin_s=0.05, history_s=1.0)

  def test_publish_broadcasts_bins_with_threshold_and_flags(self):
    self.monitor.pending = [(100.00, 400.0), (100.01, 6000.0), (100.07, 500.0)]
    self.monitor.above = True

    self.telemetry.publish_once()

    self.assertEqual(len(self.web.sent), 1)
    data, sid = self.web.sent[0]
    self.assertIsNone(sid)  # broadcast
    self.assertEqual(data['bins'], [[100.0, 6000.0, 5000.0, FLAG_ARMED],
                                    [100.05, 500.0, 5000.0, FLAG_ARMED]])
    self.assertFalse(data['history'])
    self.assertTrue(data['above'])
    self.assertEqual(data['state'], 'SCANNING')
    self.assertEqual(data['bin_s'], 0.05)

  def test_nothing_drained_sends_nothing(self):
    """No chunks means a dead or stalled mic; silence lets the UI say so."""
    self.telemetry.publish_once()
    self.assertEqual(self.web.sent, [])

  def test_threshold_and_status_are_stamped_at_publish_time(self):
    self.monitor.pending = [(100.0, 1.0)]
    self.telemetry.publish_once()
    self.monitor.threshold = 7000.0
    self.status = {'state': 'BACKUP', 'searching': True, 'vacuum_on': True}
    self.monitor.pending = [(100.1, 2.0)]
    self.telemetry.publish_once()

    rows = [row for data, _ in self.web.sent for row in data['bins']]
    self.assertEqual([row[2:] for row in rows],
                     [[5000.0, FLAG_ARMED], [7000.0, FLAG_SEARCHING | FLAG_VACUUM]])

  def test_history_goes_to_the_connecting_client_only(self):
    self.monitor.pending = [(100.0, 1.0), (100.05, 2.0)]
    self.telemetry.publish_once()
    self.web.sent.clear()

    self.telemetry.send_history('sid-a')

    data, sid = self.web.sent[0]
    self.assertEqual(sid, 'sid-a')
    self.assertTrue(data['history'])
    self.assertEqual([row[1] for row in data['bins']], [1.0, 2.0])

  def test_history_is_bounded(self):
    # history_s=1.0 at 0.05 s bins keeps the newest 20.
    self.monitor.pending = [(100.0 + 0.05 * i, float(i)) for i in range(30)]
    self.telemetry.publish_once()
    self.web.sent.clear()

    self.telemetry.send_history('sid-a')

    levels = [row[1] for row in self.web.sent[0][0]['bins']]
    self.assertEqual(levels, [float(i) for i in range(10, 30)])

  def test_history_with_nothing_recorded_is_an_empty_replay(self):
    self.telemetry.send_history('sid-a')
    data, _ = self.web.sent[0]
    self.assertEqual(data['bins'], [])
    self.assertTrue(data['history'])

  def test_spectra_are_broadcast_encoded_with_their_axis(self):
    spectrum = np.linspace(-110.0, -10.0, 513)
    self.monitor.pending_spectra = [(100.0, spectrum), (100.064, spectrum)]

    self.telemetry.publish_once()

    self.assertEqual(self.web.sent, [])  # no levels drained, no level packet
    data, sid = self.web.spectra_sent[0]
    self.assertIsNone(sid)
    self.assertEqual([row[0] for row in data['rows']], [100.0, 100.064])
    np.testing.assert_allclose(decode_spectrum(data['rows'][0][1]), spectrum, atol=0.5)
    self.assertEqual((data['sample_rate'], data['fft_size'], data['bin_hz']),
                     (16000, 1024, 15.625))
    self.assertEqual((data['db_floor'], data['db_ceil']), (DB_FLOOR, DB_CEIL))
    self.assertFalse(data['history'])

  def test_spectrum_history_keeps_the_last_window_for_a_new_client(self):
    spectrum = np.zeros(4)
    self.monitor.pending_spectra = [(100.0 + i, spectrum)
                                    for i in range(int(SPECTRUM_HISTORY_S) + 10)]
    self.telemetry.publish_once()

    self.telemetry.send_history('sid-b')

    data, sid = self.web.spectra_sent[-1]
    self.assertEqual(sid, 'sid-b')
    self.assertTrue(data['history'])
    times = [row[0] for row in data['rows']]
    self.assertEqual(times[-1] - times[0], SPECTRUM_HISTORY_S)

  def test_mode_goes_out_and_a_mode_switch_drops_the_history(self):
    self.monitor.mode = 'peak'
    self.monitor.pending = [(100.0, 9000.0)]
    self.telemetry.publish_once()
    self.assertEqual(self.web.sent[-1][0]['mode'], 'peak')

    self.monitor.mode = 'beep'
    self.monitor.pending = [(100.1, 2.0)]
    self.telemetry.publish_once()
    self.telemetry.send_history('sid-c')

    data, _ = self.web.sent[-1]
    self.assertEqual(data['mode'], 'beep')
    self.assertEqual([row[1] for row in data['bins']], [2.0])  # no loudness rows

  def test_detections_go_out_live_and_in_the_replay(self):
    self.monitor.pending = [(100.0, 1.0), (100.05, 9000.0)]
    self.monitor.pending_transitions = [(100.05, True)]
    self.telemetry.publish_once()
    self.assertEqual(self.web.sent[-1][0]['transitions'], [[100.05, 1]])

    # A crossing with no new chunk still goes out.
    self.monitor.pending_transitions = [(100.2, False)]
    self.telemetry.publish_once()
    self.assertEqual(self.web.sent[-1][0]['bins'], [])
    self.assertEqual(self.web.sent[-1][0]['transitions'], [[100.2, 0]])

    self.telemetry.publish_once()  # nothing new: nothing sent
    self.assertEqual(len(self.web.sent), 2)

    self.telemetry.send_history('sid-d')
    self.assertEqual(self.web.sent[-1][0]['transitions'], [[100.05, 1], [100.2, 0]])

  def test_ferrous_hits_go_out_live_and_in_the_replay(self):
    self.monitor.pending_ferrous = [100.0]
    self.telemetry.publish_once()  # a ferrous hit alone is worth a packet
    self.assertEqual(self.web.sent[-1][0]['ferrous'], [100.0])
    self.monitor.pending_ferrous = [101.5]
    self.telemetry.publish_once()
    self.telemetry.send_history('sid-f')
    # history_s=1.0: the hit 1.5 s older than the newest has aged out.
    self.assertEqual(self.web.sent[-1][0]['ferrous'], [101.5])

  def test_detection_history_is_bounded_by_history_s(self):
    # history_s=1.0: a crossing more than 1 s older than the newest goes.
    self.monitor.pending_transitions = [(100.0, True), (100.5, False), (101.2, True)]
    self.telemetry.publish_once()
    self.telemetry.send_history('sid-e')
    self.assertEqual(self.web.sent[-1][0]['transitions'], [[100.5, 0], [101.2, 1]])

  def test_publisher_thread_starts_and_stops(self):
    """Lifecycle only; the thread's work is publish_once, tested above. A
    huge interval keeps the thread parked in its stop-event wait."""
    telemetry = AudioTelemetry(self.monitor, self.web, lambda: self.status, interval_s=3600)
    telemetry.start()
    self.assertTrue(telemetry._thread.is_alive())
    telemetry.stop()
    self.assertIsNone(telemetry._thread)
    self.assertEqual(self.web.sent, [])

  def test_a_failing_publish_does_not_kill_the_thread(self):
    calls = []
    done = threading.Event()

    class Boom(AudioTelemetry):
      def publish_once(self):
        calls.append(1)
        if len(calls) == 1:
          raise RuntimeError("send failed")
        done.set()
        self._stop.set()

    telemetry = Boom(self.monitor, self.web, lambda: self.status, interval_s=0)
    telemetry._run()  # on this thread; returns once the second publish stops it
    self.assertTrue(done.is_set())
    self.assertEqual(len(calls), 2)


class FakeAudioMonitorTest(unittest.TestCase):
  """The dev harness's fake must feed the chart without ever reading as metal."""

  def test_synthetic_trace_stays_under_the_default_threshold(self):
    clock = [1000.0]
    fake = FakeAudioMonitor(time_fn=lambda: clock[0], rng=random.Random(1))
    self.assertEqual(fake.drain_levels(), [])  # first call only sets the epoch
    clock[0] += 12.0  # two beep periods

    levels = fake.drain_levels()

    self.assertEqual(len(levels), 480)  # 40 Hz
    self.assertGreater(max(l for _, l in levels), 4000.0)  # the beeps show up
    self.assertLess(max(l for _, l in levels), fake.threshold)
    self.assertFalse(fake.is_above())
    self.assertEqual(fake.drain_levels(), [])
    self.assertEqual(fake.drain_transitions(), [])  # never crossed

  def test_synthetic_trace_crossings_are_reported_without_reading_as_metal(self):
    clock = [1000.0]
    fake = FakeAudioMonitor(time_fn=lambda: clock[0], rng=random.Random(1))
    fake.set_audio_threshold(4000.0)
    fake.drain_levels()
    clock[0] += 12.0
    fake.drain_levels()
    transitions = fake.drain_transitions()
    self.assertGreaterEqual(len(transitions), 2)
    self.assertEqual(transitions[0][1], True)
    self.assertFalse(fake.is_above())

  def test_synthetic_spectra_show_the_beep_tone(self):
    clock = [1001.9]  # just before a beep (beeps start every 6 s from 0)
    fake = FakeAudioMonitor(time_fn=lambda: clock[0], rng=random.Random(1))
    self.assertEqual(fake.drain_spectra(), [])
    clock[0] += 0.4

    spectra = fake.drain_spectra()

    freqs = fake.spectrum.frequencies()
    above_hum = freqs > fake.MOTOR_HZ * (fake.MOTOR_HARMONICS + 0.5)
    peaks = [freqs[above_hum][int(np.argmax(s[above_hum]))] for _, s in spectra[1:]]
    self.assertTrue(all(abs(f - fake.BEEP_HZ) < fake.spectrum.bin_hz for f in peaks))
    self.assertEqual(fake.spectrum_info()['sample_rate'], fake.SAMPLE_RATE)


if __name__ == "__main__":
  unittest.main()
