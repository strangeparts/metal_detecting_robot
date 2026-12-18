"""Unit tests for AudioStream, the web UI Listen button's feed."""
import base64
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "dev"), HERE):
  if path not in sys.path:
    sys.path.insert(0, path)

from audio_stream import AudioStream, encode_pcm  # noqa: E402
from fakes import FakeAudioMonitor  # noqa: E402


class ScriptedMonitor:
  """AudioMonitor stand-in whose raw chunks the test sets directly."""

  def __init__(self, sample_rate=16000):
    self.sample_rate = sample_rate
    self.capture_calls = []
    self.pending = []

  def set_raw_capture(self, enabled):
    self.capture_calls.append(enabled)

  def drain_raw_chunks(self):
    chunks, self.pending = self.pending, []
    return chunks


class RecordingWebServer:
  def __init__(self):
    self.sent = []

  def send_audio_stream(self, data, sid):
    self.sent.append((data, sid))


def decode(pcm):
  return np.frombuffer(base64.b64decode(pcm), dtype='<i2').tolist()


class EncodePcmTest(unittest.TestCase):

  def test_round_trips_as_little_endian_int16(self):
    chunks = [np.array([0, 1, -1], dtype=np.int16), np.array([32767, -32768], dtype=np.int16)]
    self.assertEqual(decode(encode_pcm(chunks)), [0, 1, -1, 32767, -32768])
    # Byte order is fixed, not the host's: 1 is 01 00.
    self.assertEqual(base64.b64decode(encode_pcm([np.array([1], dtype=np.int16)])), b'\x01\x00')


class AudioStreamTest(unittest.TestCase):

  def setUp(self):
    self.monitor = ScriptedMonitor()
    self.server = RecordingWebServer()
    self.stream = AudioStream(self.monitor, self.server)

  def test_capture_follows_the_listener_set(self):
    """On with the first listener, off with the last, untouched between."""
    self.stream.set_listening("a", True)
    self.stream.set_listening("b", True)
    self.stream.set_listening("a", False)
    self.assertEqual(self.monitor.capture_calls, [True])
    self.stream.set_listening("b", False)
    self.assertEqual(self.monitor.capture_calls, [True, False])
    self.assertEqual(self.stream.listener_count, 0)

  def test_unknown_client_leaving_changes_nothing(self):
    """Every disconnect reports Listen off, listening or not."""
    with self.assertNoLogs("audio_stream", level="INFO"):
      self.stream.set_listening("never-listened", False)
    self.assertEqual(self.monitor.capture_calls, [])

  def test_logs_only_real_listener_changes(self):
    with self.assertLogs("audio_stream", level="INFO") as logs:
      self.stream.set_listening("a", True)
      self.stream.set_listening("a", True)
      self.stream.set_listening("a", False)
    self.assertEqual(len(logs.output), 2)

  def test_repeat_listen_from_one_client_counts_once(self):
    """A reconnecting tab re-sends Listen on; it must not double up."""
    self.stream.set_listening("a", True)
    self.stream.set_listening("a", True)
    self.assertEqual(self.stream.listener_count, 1)
    self.assertEqual(self.monitor.capture_calls, [True])

  def test_sends_drained_audio_to_each_listener_only(self):
    self.stream.set_listening("a", True)
    self.stream.set_listening("b", True)
    self.monitor.pending = [np.array([1, 2], dtype=np.int16), np.array([3], dtype=np.int16)]
    self.stream.publish_once()
    self.assertEqual(sorted(sid for _, sid in self.server.sent), ["a", "b"])
    for data, _ in self.server.sent:
      self.assertEqual(data["rate"], 16000)
      self.assertEqual(decode(data["pcm"]), [1, 2, 3])

  def test_nothing_sent_without_audio_or_listeners(self):
    self.stream.publish_once()
    self.monitor.pending = [np.array([1], dtype=np.int16)]
    self.stream.publish_once()
    self.assertEqual(self.server.sent, [])

  def test_unknown_sample_rate_falls_back_to_16k(self):
    self.monitor.sample_rate = None
    self.stream.set_listening("a", True)
    self.monitor.pending = [np.array([1], dtype=np.int16)]
    self.stream.publish_once()
    self.assertEqual(self.server.sent[0][0]["rate"], 16000)


class FakeMonitorAudioTest(unittest.TestCase):
  """The dev harness fake produces playable audio once capture is on."""

  def test_synthesizes_samples_for_the_elapsed_time(self):
    clock = [1000.0]
    fake = FakeAudioMonitor(time_fn=lambda: clock[0])
    self.assertEqual(fake.drain_raw_chunks(), [])  # capture off
    fake.set_raw_capture(True)
    self.assertEqual(fake.drain_raw_chunks(), [])  # first call anchors the clock
    clock[0] += 0.5
    chunks = fake.drain_raw_chunks()
    self.assertEqual(sum(len(c) for c in chunks), 8000)
    self.assertTrue(all(c.dtype == np.int16 for c in chunks))
    self.assertEqual(fake.drain_raw_chunks(), [])  # no time passed


if __name__ == "__main__":
  unittest.main()
