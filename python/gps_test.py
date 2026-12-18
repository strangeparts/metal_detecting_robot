"""Unit tests for the NTRIP client and GPS wrapper in gps.py.

The RTCM frame parser, the leaky-bucket queue and the budgeted drain are
pure logic once the socket and the Bridge are faked, so the whole module
is testable on a laptop. Bridge is patched to a recorder; the caster is a
scripted socket whose recv() returns pre-cut byte slices and then raises
so the reader thread drops out of its loop. Clocks are injected by
patching gps.time - nothing here sleeps.

Needs python/dev on sys.path for the `arduino` stub package that gps.py
imports at module load.

    cd python && dev/.venv/bin/python -m unittest gps_test
"""

import base64
import os
import queue
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "dev"), HERE):
  if path not in sys.path:
    sys.path.insert(0, path)

import gps  # noqa: E402
from gps import GPS, RTCMClient, blacklist_types  # noqa: E402


def rtcm_frame(msg_type, payload_len=10, fill=0xAB):
  """Build a syntactically valid RTCM3 frame carrying the given 12-bit type.

  Layout: 0xD3, 6 reserved bits + 10-bit length, payload, 3-byte CRC. The
  type sits in the first 12 bits of the payload. The client drops frames
  whose CRC-24Q does not match, so the CRC is computed with the bitwise
  reference implementation below rather than the table one under test.
  """
  assert 0 <= msg_type < 4096
  assert 2 <= payload_len < 1024
  payload = bytearray([fill] * payload_len)
  payload[0] = (msg_type >> 4) & 0xFF
  payload[1] = ((msg_type & 0x0F) << 4) | (payload[1] & 0x0F)
  header = bytes([0xD3, (payload_len >> 8) & 0x03, payload_len & 0xFF])
  body = header + bytes(payload)
  return body + reference_crc24q(body).to_bytes(3, "big")


def reference_crc24q(data):
  """Bit-at-a-time CRC-24Q (poly 0x1864CFB, init 0), straight from RTCM 10403."""
  crc = 0
  for b in data:
    crc ^= b << 16
    for _ in range(8):
      crc <<= 1
      if crc & 0x1000000:
        crc ^= 0x1864CFB
  return crc & 0xFFFFFF


# A real RTCM 1005 (stationary reference station ARP) frame: the worked
# example from RTCM 10403, with its published CRC 0x360B98. It is independent
# of both CRC implementations here, so it pins them to the standard.
RTCM_1005_EXAMPLE = bytes.fromhex("D300133ED7D30202980EDEEF34B4BD62AC0941986F33360B98")


def chunked(*chunks, last=True):
  """Encode byte strings as an HTTP chunked body, one chunk each."""
  out = b"".join(b"%x\r\n" % len(c) + c + b"\r\n" for c in chunks)
  return out + (b"0\r\n\r\n" if last else b"")


def cut_every(data, n):
  """Split data into n-byte slices, as a socket might deliver it."""
  return [data[i:i + n] for i in range(0, len(data), n)]


class FakeBridge:
  """Records Bridge.call invocations; per-function return/raise scripts."""

  def __init__(self):
    self.calls = []
    self.returns = {}
    self.raises = {}

  def call(self, name, *args, **kwargs):
    self.calls.append((name, args, kwargs))
    if name in self.raises:
      raise self.raises[name]
    value = self.returns.get(name, True)
    return value(*args) if callable(value) else value

  def names(self):
    return [c[0] for c in self.calls]


class ScriptedSocket:
  """A socket whose recv() hands back scripted slices, then ends the stream."""

  def __init__(self, slices, trailer=RuntimeError("scripted end")):
    self.slices = list(slices)
    self.trailer = trailer
    self.sent = b""
    self.timeouts = []
    self.closed = False

  def settimeout(self, t):
    self.timeouts.append(t)

  def connect(self, addr):
    self.addr = addr

  def sendall(self, data):
    self.sent += data

  def recv(self, n):
    if self.slices:
      return self.slices.pop(0)
    raise self.trailer

  def close(self):
    self.closed = True


class ManualClock:

  def __init__(self, t=100.0):
    self.t = t

  def monotonic(self):
    return self.t

  def advance(self, s):
    self.t += s


def make_client(**kw):
  args = dict(host="caster.test", mount="MOUNT", user="u", password="p")
  args.update(kw)
  return RTCMClient(**args)


class Crc24qTest(unittest.TestCase):

  def test_real_rtcm_1005_frame_matches_published_crc(self):
    body, crc = RTCM_1005_EXAMPLE[:-3], RTCM_1005_EXAMPLE[-3:]
    self.assertEqual(gps.crc24q(body), 0x360B98)
    self.assertEqual(gps.crc24q(body).to_bytes(3, "big"), crc)

  def test_table_matches_bitwise_reference(self):
    for data in (b"", b"\x00", b"\xd3", bytes(range(256)), b"\xff" * 1029):
      self.assertEqual(gps.crc24q(data), reference_crc24q(data))

  def test_crc_over_whole_frame_is_zero(self):
    # The CRC-24Q residue property: CRC(body + crc) == 0.
    self.assertEqual(gps.crc24q(RTCM_1005_EXAMPLE), 0)


class ChunkedDecoderTest(unittest.TestCase):

  def _decode(self, slices):
    d = gps.ChunkedDecoder()
    pieces = []
    for s in slices:
      pieces.extend(d.feed(s))
    return d, pieces

  def test_decodes_whole_body_in_one_feed(self):
    d, pieces = self._decode([chunked(b"hello", b"world", last=False)])
    self.assertEqual(b"".join(p for _, p in pieces), b"helloworld")
    self.assertEqual([s for s, _ in pieces], [True, True])
    self.assertEqual(d.chunks, 2)
    self.assertFalse(d.finished)

  def test_any_split_of_the_body_decodes_the_same(self):
    # Every cut point, including inside the hex size line, inside the
    # CRLFs and inside the data, must yield the same body and boundaries.
    body = chunked(b"a" * 20, b"b" * 300, b"c", last=False)
    for n in (1, 2, 3, 5, 7, 64):
      d, pieces = self._decode(cut_every(body, n))
      self.assertEqual(b"".join(p for _, p in pieces), b"a" * 20 + b"b" * 300 + b"c", n)
      self.assertEqual(sum(1 for s, _ in pieces if s), 3, n)
      self.assertEqual(d.chunks, 3)

  def test_size_line_split_across_reads(self):
    # "12c" (300) arrives as "1" then "2c\r\n...": must not parse as 0x1.
    body = chunked(b"x" * 300, last=False)
    d, pieces = self._decode([body[:1], body[1:]])
    self.assertEqual(b"".join(p for _, p in pieces), b"x" * 300)

  def test_chunk_extension_and_uppercase_hex(self):
    d, pieces = self._decode([b"1A;name=value\r\n" + b"z" * 26 + b"\r\n"])
    self.assertEqual(b"".join(p for _, p in pieces), b"z" * 26)

  def test_zero_chunk_finishes_and_ignores_the_rest(self):
    d, pieces = self._decode([chunked(b"abc") + b"trailer junk"])
    self.assertTrue(d.finished)
    self.assertEqual(b"".join(p for _, p in pieces), b"abc")

  def test_bad_size_line_raises(self):
    with self.assertRaisesRegex(ValueError, "bad chunk size"):
      gps.ChunkedDecoder().feed(b"zz\r\nabc")

  def test_signed_prefixed_or_empty_size_raises(self):
    # int(x, 16) would accept all but the empty one, and a negative size
    # used to spin forever instead of raising.
    for size in (b"-6", b"+6", b"0x6", b"1_0", b""):
      with self.subTest(size=size):
        with self.assertRaisesRegex(ValueError, "bad chunk size"):
          gps.ChunkedDecoder().feed(b"1\r\nX\r\n" + size + b"\r\nZZZZZZ")

  def test_missing_crlf_after_data_raises(self):
    with self.assertRaisesRegex(ValueError, "missing CRLF"):
      gps.ChunkedDecoder().feed(b"3\r\nabcXY3\r\n")

  def test_endless_size_line_raises(self):
    with self.assertRaisesRegex(ValueError, "too long"):
      gps.ChunkedDecoder().feed(b"1" * 300)


class RTCMFramerTest(unittest.TestCase):

  def test_real_frame_passes(self):
    f = gps.RTCMFramer()
    self.assertEqual(f.feed(RTCM_1005_EXAMPLE), [RTCM_1005_EXAMPLE])
    self.assertEqual(RTCMClient._parse_rtcm_type(RTCM_1005_EXAMPLE), 1005)
    self.assertEqual((f.frames_ok, f.crc_failures, f.resync_bytes_skipped), (1, 0, 0))
    self.assertFalse(f.in_frame)

  def test_frame_split_byte_by_byte(self):
    f = gps.RTCMFramer()
    out = []
    for b in cut_every(RTCM_1005_EXAMPLE, 1):
      out.extend(f.feed(b))
    self.assertEqual(out, [RTCM_1005_EXAMPLE])

  def test_crc_corrupted_frame_is_dropped_and_next_frame_survives(self):
    bad = bytearray(rtcm_frame(1077, payload_len=40))
    bad[10] ^= 0x01
    good = rtcm_frame(1087, payload_len=40)
    f = gps.RTCMFramer()
    frames = f.feed(bytes(bad) + good)
    self.assertEqual(frames, [good])
    self.assertEqual(f.frames_ok, 1)
    self.assertGreaterEqual(f.crc_failures, 1)
    # Everything of the bad frame was skipped one byte at a time.
    self.assertEqual(f.resync_bytes_skipped, len(bad))

  def test_false_preamble_in_garbage_does_not_swallow_real_frames(self):
    # 0xD3 0x00 0x40 claims a 64-byte payload that would span the two real
    # frames after it. The old length-only parser forwarded that bogus
    # 70-byte "frame" and lost both real ones; CRC sync must keep them.
    garbage = b"\x01\x02\xd3\x00\x40\x99"
    frames_in = [rtcm_frame(1005, payload_len=19), rtcm_frame(1077, payload_len=40)]
    f = gps.RTCMFramer()
    out = f.feed(garbage + b"".join(frames_in) + b"\x00" * 64)
    self.assertEqual(out, frames_in)
    self.assertEqual(f.crc_failures, 1)

  def test_reserved_bits_set_is_not_a_header(self):
    f = gps.RTCMFramer()
    out = f.feed(b"\xd3\xff\xff" + rtcm_frame(1005))
    self.assertEqual(out, [rtcm_frame(1005)])
    self.assertEqual(f.crc_failures, 0)
    self.assertEqual(f.resync_bytes_skipped, 3)

  def test_garbage_only_is_discarded_not_buffered(self):
    f = gps.RTCMFramer()
    self.assertEqual(f.feed(b"\x00" * 5000), [])
    self.assertFalse(f.in_frame)
    self.assertEqual(f.resync_bytes_skipped, 5000)

  def test_chunk_headers_left_in_stream_are_dropped_by_crc(self):
    # What the old client did with a chunked body: chunk framing bytes
    # spliced into the middle of a frame. That frame must be dropped, not
    # forwarded, and the frames after it still parse.
    f1, f2, f3 = rtcm_frame(1077, payload_len=60), rtcm_frame(1087), rtcm_frame(1097)
    raw = chunked(f1[:30], f1[30:] + f2, f3, last=False)
    out = gps.RTCMFramer().feed(raw)
    self.assertNotIn(f1, out)
    self.assertEqual(out, [f2, f3])

  def test_reset_drops_partial_frame_keeps_counters(self):
    f = gps.RTCMFramer()
    f.feed(RTCM_1005_EXAMPLE + RTCM_1005_EXAMPLE[:5])
    self.assertTrue(f.in_frame)
    f.reset()
    self.assertFalse(f.in_frame)
    self.assertEqual(f.frames_ok, 1)


class ParseRtcmTypeTest(unittest.TestCase):

  def test_extracts_twelve_bit_type(self):
    for t in (1005, 1074, 1077, 1230, 4095, 0):
      self.assertEqual(RTCMClient._parse_rtcm_type(rtcm_frame(t)), t)

  def test_short_frame_is_minus_one(self):
    self.assertEqual(RTCMClient._parse_rtcm_type(b"\xd3\x00\x01\x00\x00"), -1)


class SendChunksTest(unittest.TestCase):

  def test_splits_frame_on_chunk_size(self):
    c = make_client(chunk_size=4)
    msg = bytes(range(10))
    c._send_chunks(msg, 1005)
    msg_type, chunks = c._msg_queue.get_nowait()
    self.assertEqual(msg_type, 1005)
    self.assertEqual(chunks, [msg[0:4], msg[4:8], msg[8:10]])
    self.assertEqual(b"".join(chunks), msg)

  def test_frame_smaller_than_chunk_is_one_chunk(self):
    c = make_client(chunk_size=230)
    c._send_chunks(b"abc", 1005)
    self.assertEqual(c._msg_queue.get_nowait(), (1005, [b"abc"]))

  def test_full_queue_drops_oldest_and_keeps_newest(self):
    c = make_client()
    c._msg_queue = queue.Queue(maxsize=2)
    c._send_chunks(b"first", 1)
    c._send_chunks(b"second", 2)
    with self.assertLogs("gps", level="WARNING") as logs:
      c._send_chunks(b"third", 3)
    self.assertIn("dropping oldest", logs.output[0])
    self.assertEqual([c._msg_queue.get_nowait()[0] for _ in range(2)], [2, 3])
    self.assertTrue(c._msg_queue.empty())

  def test_drop_warning_is_rate_limited(self):
    # A backlog that lasts minutes must not log every dropped frame.
    c = make_client()
    c._msg_queue = queue.Queue(maxsize=1)
    c._send_chunks(b"seed", 0)
    with self.assertLogs("gps", level="WARNING") as logs:
      for i in range(gps.DROP_LOG_EVERY):
        c._send_chunks(b"x", i)
    self.assertEqual(c.frames_dropped, gps.DROP_LOG_EVERY)
    # The first drop, then the DROP_LOG_EVERY-th.
    self.assertEqual(len(logs.output), 2)
    self.assertIn("(1 dropped since start)", logs.output[0])
    self.assertIn(f"({gps.DROP_LOG_EVERY} dropped since start)", logs.output[1])

  def test_full_queue_race_is_swallowed(self):
    # If the consumer drained the queue between put_nowait failing and our
    # get_nowait, the get raises Empty; the frame is simply dropped.
    c = make_client()
    c._msg_queue = mock.Mock()
    c._msg_queue.put_nowait.side_effect = queue.Full
    c._msg_queue.get_nowait.side_effect = queue.Empty
    c._send_chunks(b"x", 1)  # must not raise


class ProcessQueueTest(unittest.TestCase):

  def setUp(self):
    self.bridge = FakeBridge()
    self.clock = ManualClock()
    patcher = mock.patch.object(gps, "Bridge", self.bridge)
    patcher.start()
    self.addCleanup(patcher.stop)
    patcher = mock.patch.object(gps.time, "monotonic", self.clock.monotonic)
    patcher.start()
    self.addCleanup(patcher.stop)

  def test_sends_every_chunk_then_commits(self):
    c = make_client(chunk_size=2)
    c._send_chunks(b"abcd", 1005)
    c.process_queue(timeout=7)
    self.assertEqual(self.bridge.calls, [
      ("send_rtcm_chunk", (b"ab",), {"timeout": 7}),
      ("send_rtcm_chunk", (b"cd",), {"timeout": 7}),
      ("commit_rtcm_message", (), {"timeout": 7}),
    ])
    self.assertTrue(c._msg_queue.empty())

  def test_empty_queue_touches_nothing(self):
    make_client().process_queue()
    self.assertEqual(self.bridge.calls, [])

  def test_drains_multiple_frames_within_budget(self):
    c = make_client()
    for t in (1, 2, 3):
      c._send_chunks(b"x", t)
    c.process_queue()
    self.assertEqual(self.bridge.names().count("commit_rtcm_message"), 3)

  def test_small_budget_still_sends_one_whole_frame(self):
    # The driver-tick budget is smaller than one frame's Bridge round trips;
    # it must still make progress, one complete frame per call.
    c = make_client(chunk_size=1)
    c._send_chunks(b"ab", 1)
    c._send_chunks(b"cd", 2)
    self.bridge.returns["send_rtcm_chunk"] = lambda *a: self.clock.advance(0.03)
    c.process_queue(time_budget_s=0.04)
    self.assertEqual(self.bridge.names(),
                     ["send_rtcm_chunk", "send_rtcm_chunk", "commit_rtcm_message"])
    self.assertEqual(c._msg_queue.qsize(), 1)

  def test_stops_draining_once_budget_is_spent(self):
    c = make_client()
    for t in (1, 2, 3):
      c._send_chunks(b"x", t)
    # Every bridge call burns more than the whole budget, so the loop
    # condition fails after the first frame and two stay queued.
    self.bridge.returns["send_rtcm_chunk"] = lambda *a: self.clock.advance(1.0)
    c.process_queue(time_budget_s=0.1)
    self.assertEqual(self.bridge.names().count("commit_rtcm_message"), 1)
    self.assertEqual(c._msg_queue.qsize(), 2)

  def test_chunk_error_is_logged_and_frame_still_committed(self):
    c = make_client(chunk_size=1)
    c._send_chunks(b"ab", 1)
    self.bridge.raises["send_rtcm_chunk"] = RuntimeError("bridge down")
    with self.assertLogs("gps", level="ERROR") as logs:
      c.process_queue()
    self.assertEqual(self.bridge.names(),
                     ["send_rtcm_chunk", "send_rtcm_chunk", "commit_rtcm_message"])
    self.assertTrue(any("send_rtcm_chunk" in line for line in logs.output))
    self.assertTrue(c._msg_queue.empty())

  def test_commit_returning_false_is_warned_not_retried(self):
    c = make_client()
    c._send_chunks(b"x", 1)
    self.bridge.returns["commit_rtcm_message"] = False
    with self.assertLogs("gps", level="WARNING") as logs:
      c.process_queue()
    self.assertIn("commit returned False", logs.output[0])
    self.assertTrue(c._msg_queue.empty())

  def test_commit_error_is_logged_and_frame_dropped(self):
    c = make_client()
    c._send_chunks(b"x", 1)
    self.bridge.raises["commit_rtcm_message"] = RuntimeError("timeout")
    with self.assertLogs("gps", level="ERROR"):
      c.process_queue()
    self.assertTrue(c._msg_queue.empty())


class ConnectTest(unittest.TestCase):

  def _connect_with(self, header_bytes):
    sock = ScriptedSocket([bytes([b]) for b in header_bytes])
    with mock.patch.object(gps.socket, "socket", return_value=sock):
      c = make_client(port="2101", sock_timeout=3.5, user_agent="UA/1")
      return c, c._connect(), sock

  def test_sends_basic_auth_request_and_returns_socket(self):
    c, s, sock = self._connect_with(b"ICY 200 OK\r\n\r\n")
    self.assertIs(s, sock)
    self.assertEqual(sock.addr, ("caster.test", 2101))
    req = sock.sent.decode("ascii")
    self.assertTrue(req.startswith("GET /MOUNT HTTP/1.1\r\n"))
    self.assertIn("Host: caster.test\r\n", req)
    self.assertIn("User-Agent: UA/1\r\n", req)
    auth = base64.b64encode(b"u:p").decode("ascii")
    self.assertIn(f"Authorization: Basic {auth}\r\n", req)
    self.assertTrue(req.endswith("\r\n\r\n"))
    # Handshake at 10s, then the configured read timeout for streaming.
    self.assertEqual(sock.timeouts, [10, 3.5])

  def test_http_200_is_accepted(self):
    c, s, sock = self._connect_with(b"HTTP/1.1 200 OK\r\nX: y\r\n\r\n")
    self.assertIs(s, sock)
    self.assertFalse(c.chunked)

  def test_requests_ntrip_2(self):
    _, _, sock = self._connect_with(b"ICY 200 OK\r\n\r\n")
    self.assertIn("Ntrip-Version: Ntrip/2.0\r\n", sock.sent.decode("ascii"))

  def test_chunked_response_is_detected_and_headers_logged(self):
    with self.assertLogs("gps", level="INFO") as logs:
      c, _, _ = self._connect_with(
        b"HTTP/1.1 200 OK\r\nNtrip-Version: Ntrip/2.0\r\n"
        b"Transfer-Encoding: Chunked\r\nContent-Type: gnss/data\r\n\r\n")
    self.assertTrue(c.chunked)
    self.assertIn("chunked=True", logs.output[0])
    self.assertIn("Transfer-Encoding: Chunked", logs.output[0])
    # The request (and its Authorization header) is never logged.
    self.assertNotIn("Authorization", "".join(logs.output))

  def test_icy_response_is_not_chunked(self):
    c, _, _ = self._connect_with(b"ICY 200 OK\r\n\r\n")
    self.assertFalse(c.chunked)

  def test_is_chunked_ignores_status_line_and_other_headers(self):
    self.assertFalse(RTCMClient._is_chunked(b"HTTP/1.1 200 chunked\r\nX-Note: chunked\r\n\r\n"))
    self.assertTrue(RTCMClient._is_chunked(b"HTTP/1.1 200 OK\r\ntransfer-encoding:chunked\r\n\r\n"))

  def test_non_200_raises_with_header(self):
    with self.assertRaisesRegex(RuntimeError, r"(?s)handshake failed.*401"):
      self._connect_with(b"HTTP/1.1 401 Unauthorized\r\n\r\n")

  def test_closed_before_headers_raises(self):
    sock = ScriptedSocket([b"H", b"T", b""], trailer=AssertionError("recv past EOF"))
    with mock.patch.object(gps.socket, "socket", return_value=sock):
      with self.assertRaisesRegex(RuntimeError, "closed before headers"):
        make_client()._connect()


class RunLoopTest(unittest.TestCase):
  """Drive _run() synchronously: the scripted socket ends the stream with
  an exception, and a patched time.sleep sets the stop flag so the loop
  exits after exactly one reconnect attempt."""

  def setUp(self):
    self.client = make_client(blacklist_types=None, chunk_size=1000)
    self.sleeps = []

  def _run_with(self, slices):
    sock = ScriptedSocket(slices)

    def sleep(secs):
      self.sleeps.append(secs)
      self.client._stop.set()

    with mock.patch.object(self.client, "_connect", return_value=sock), \
         mock.patch.object(gps.time, "sleep", sleep):
      self.client._run()
    return sock

  def _queued_types(self):
    out = []
    while not self.client._msg_queue.empty():
      out.append(self.client._msg_queue.get_nowait()[0])
    return out

  def test_complete_frame_in_one_recv_is_queued(self):
    self._run_with([rtcm_frame(1005)])
    self.assertEqual(self._queued_types(), [1005])

  def test_frame_split_across_recvs_is_reassembled(self):
    f = rtcm_frame(1077, payload_len=40)
    self._run_with([f[:2], f[2:20], f[20:]])
    self.assertEqual(self._queued_types(), [1077])
    self.assertEqual(self.client.bytes_seen, len(f))

  def test_several_frames_in_one_recv_all_parse(self):
    self._run_with([rtcm_frame(1005) + rtcm_frame(1074) + rtcm_frame(1230)])
    self.assertEqual(self._queued_types(), [1005, 1074, 1230])

  def test_garbage_before_preamble_is_skipped(self):
    self._run_with([b"\x00\x11\x22" + rtcm_frame(1005)])
    self.assertEqual(self._queued_types(), [1005])

  def test_blacklisted_types_are_dropped(self):
    self.client.blacklist_types = {1008, 1033}
    self._run_with([rtcm_frame(1008) + rtcm_frame(1005) + rtcm_frame(1033)])
    self.assertEqual(self._queued_types(), [1005])

  def test_incomplete_tail_waits_for_more_data(self):
    f = rtcm_frame(1005)
    self._run_with([f[:-1]])
    self.assertEqual(self._queued_types(), [])

  def test_long_run_without_preamble_is_discarded_and_parsing_continues(self):
    # 6000 bytes with no preamble cannot form a frame. The framer discards
    # them rather than buffering, and a real frame arriving in the next recv
    # must still parse.
    self._run_with([b"\x00" * 6000, rtcm_frame(1005)])
    self.assertEqual(self._queued_types(), [1005])
    self.assertEqual(self.client.bytes_seen, 6000 + len(rtcm_frame(1005)))

  def _run_chunked(self, slices):
    """Like _run_with, but the scripted connect declares a chunked body."""
    sock = ScriptedSocket(slices)

    def connect():
      self.client.chunked = True
      return sock

    def sleep(secs):
      self.client._stop.set()

    with mock.patch.object(self.client, "_connect", side_effect=connect), \
         mock.patch.object(gps.time, "sleep", sleep):
      self.client._run()
    return sock

  def test_chunked_body_is_dechunked_at_awkward_boundaries(self):
    # Chunk boundaries inside frames (f1 split across two chunks, f3 split
    # across two more), and socket reads that split chunk size lines and
    # CRLFs: every frame must come out intact and in order.
    f1, f2, f3 = (rtcm_frame(1077, payload_len=60), rtcm_frame(1087),
                  rtcm_frame(1230, payload_len=30))
    body = chunked(f1[:7], f1[7:] + f2 + f3[:1], f3[1:], last=False)
    for n in (1, 3, 11, 4096):
      with self.subTest(read_size=n):
        self.setUp()
        self._run_chunked(cut_every(body, n))
        self.assertEqual(self._queued_types(), [1077, 1087, 1230])
        st = self.client.stats()
        self.assertEqual((st["frames_ok"], st["crc_failures"]), (3, 0))
        self.assertEqual(st["resync_bytes_skipped"], 0)
        self.assertEqual(st["chunks_seen"], 3)
        self.assertEqual(st["chunk_splits_mid_frame"], 2)
        self.assertTrue(st["chunked"])

  def test_chunk_per_frame_counts_no_mid_frame_splits(self):
    self._run_chunked([chunked(rtcm_frame(1005), rtcm_frame(1077), last=False)])
    self.assertEqual(self._queued_types(), [1005, 1077])
    self.assertEqual(self.client.chunk_splits_mid_frame, 0)

  def test_corrupt_frame_in_stream_is_not_forwarded(self):
    bad = bytearray(rtcm_frame(1077, payload_len=40))
    bad[-1] ^= 0xFF
    self._run_with([rtcm_frame(1005) + bytes(bad) + rtcm_frame(1087)])
    self.assertEqual(self._queued_types(), [1005, 1087])
    self.assertGreaterEqual(self.client.framer.crc_failures, 1)

  def test_real_frame_is_forwarded_byte_for_byte(self):
    self._run_with([b"\x00junk" + RTCM_1005_EXAMPLE])
    msg_type, chunks = self.client._msg_queue.get_nowait()
    self.assertEqual((msg_type, b"".join(chunks)), (1005, RTCM_1005_EXAMPLE))

  def test_end_of_chunked_stream_reconnects(self):
    with self.assertLogs("gps", level="ERROR") as logs:
      self._run_chunked([chunked(rtcm_frame(1005))])
    self.assertEqual(self._queued_types(), [1005])
    self.assertIn("ended the chunked stream", logs.output[0])

  def test_broken_chunk_framing_reconnects(self):
    with self.assertLogs("gps", level="ERROR") as logs:
      self._run_chunked([b"nothex\r\n"])
    self.assertIn("bad chunk size", logs.output[0])
    self.assertFalse(self.client.connected)

  def test_blacklisted_frames_are_counted(self):
    self.client.blacklist_types = {1008}
    self._run_with([rtcm_frame(1008) + rtcm_frame(1005)])
    self.assertEqual(self.client.frames_blacklisted, 1)

  def test_stats_are_logged_once_per_interval(self):
    clock = ManualClock()
    frame = rtcm_frame(1005)
    # Each scripted recv advances the clock. The first check only starts
    # the interval; then +60 s logs, +1 s does not, +59 s (60 since) logs.
    steps = iter([0.0, 60.0, 1.0, 59.0])
    sock = ScriptedSocket([frame] * 4)
    real_recv = sock.recv

    def recv(n):
      data = real_recv(n)
      clock.advance(next(steps))
      return data

    sock.recv = recv

    def sleep(secs):
      self.client._stop.set()

    with mock.patch.object(self.client, "_connect", return_value=sock), \
         mock.patch.object(gps.time, "monotonic", clock.monotonic), \
         mock.patch.object(gps.time, "sleep", sleep), \
         self.assertLogs("gps", level="INFO") as logs:
      self.client._run()
    stats_lines = [line for line in logs.output if "RTCM stats" in line]
    self.assertEqual(len(stats_lines), 2)
    self.assertIn("frames ok 2, CRC fail 0, resync bytes skipped 0", stats_lines[0])
    self.assertIn("frames ok 4,", stats_lines[1])
    self.assertIn("chunked False", stats_lines[1])

  def test_disconnect_marks_not_connected_and_sleeps_reconnect_delay(self):
    self.client.reconnect_secs = 2.5
    sock = self._run_with([rtcm_frame(1005)])
    self.assertFalse(self.client.connected)
    self.assertEqual(self.sleeps, [2.5])
    self.assertTrue(sock.closed)

  def test_empty_recv_is_treated_as_caster_close(self):
    # The trailer is a distinct failure, so the assertions below can only
    # be satisfied by the `if not data: raise` guard itself - without it
    # the reader would spin on b"" forever instead of reconnecting.
    sock = ScriptedSocket([b""], trailer=AssertionError("recv past EOF"))

    def sleep(secs):
      self.client._stop.set()

    with mock.patch.object(self.client, "_connect", return_value=sock), \
         mock.patch.object(gps.time, "sleep", sleep), \
         self.assertLogs("gps", level="ERROR") as logs:
      self.client._run()
    self.assertIn("Caster closed connection", logs.output[0])
    self.assertNotIn("recv past EOF", logs.output[0])
    self.assertFalse(self.client.connected)

  def test_connect_failure_reconnects_without_a_socket(self):
    def sleep(secs):
      self.client._stop.set()

    with mock.patch.object(self.client, "_connect", side_effect=OSError("refused")), \
         mock.patch.object(gps.time, "sleep", sleep), \
         self.assertLogs("gps", level="ERROR"):
      self.client._run()
    self.assertFalse(self.client.connected)

  def test_socket_close_error_is_ignored(self):
    sock = self._run_with([])
    sock.close = mock.Mock(side_effect=OSError("already closed"))
    # Re-run once more; the stop flag is already set so only cleanup runs.
    with mock.patch.object(self.client, "_connect", return_value=sock):
      self.client._run()


class LifecycleTest(unittest.TestCase):

  def test_start_returns_self_and_thread_is_daemon(self):
    c = make_client()
    c._t = mock.Mock()
    self.assertIs(c.start(), c)
    c._t.start.assert_called_once()
    self.assertTrue(RTCMClient(host="h", mount="m", user="u", password="p")._t.daemon)

  def test_stop_sets_flag_and_join_forwards_timeout(self):
    c = make_client()
    c._t = mock.Mock()
    c.stop()
    self.assertTrue(c._stop.is_set())
    c.join(timeout=0.5)
    c._t.join.assert_called_once_with(0.5)

  def test_constructor_coerces_types(self):
    c = make_client(port="2102", chunk_size="16", reconnect_secs="1",
                    sock_timeout="2", blacklist_types=[1, 1, 2])
    self.assertEqual((c.port, c.chunk_size), (2102, 16))
    self.assertEqual((c.reconnect_secs, c.sock_timeout), (1.0, 2.0))
    self.assertEqual(c.blacklist_types, {1, 2})
    self.assertIsNone(make_client(blacklist_types=[]).blacklist_types)


class GPSTest(unittest.TestCase):

  def setUp(self):
    self.bridge = FakeBridge()
    patcher = mock.patch.object(gps, "Bridge", self.bridge)
    patcher.start()
    self.addCleanup(patcher.stop)
    # Never open a socket to EarthScope from a unit test.
    patcher = mock.patch.object(RTCMClient, "start", lambda self: self)
    patcher.start()
    self.addCleanup(patcher.stop)
    self.g = GPS("user", "pass")

  def test_constructs_earthscope_client_with_blacklist(self):
    c = self.g.rtcm_client
    self.assertEqual((c.host, c.mount, c.port), ("ntrip.earthscope.org", "P041_RTCM3P3", 2101))
    self.assertEqual((c.user, c.password), ("user", "pass"))
    self.assertEqual(c.blacklist_types, set(blacklist_types))
    self.assertEqual(self.g.get_enu_origin(), (90, 0, -1))

  def test_process_rtcm_queue_delegates(self):
    with mock.patch.object(self.g.rtcm_client, "process_queue") as pq:
      self.g.process_rtcm_queue()
    pq.assert_called_once_with(time_budget_s=0.1)

  def test_process_rtcm_queue_passes_budget(self):
    with mock.patch.object(self.g.rtcm_client, "process_queue") as pq:
      self.g.process_rtcm_queue(time_budget_s=0.04)
    pq.assert_called_once_with(time_budget_s=0.04)

  def test_bridge_getters(self):
    self.bridge.returns.update({
      "get_latitude": 39.7012, "get_longitude": -105.2041, "get_altitude": 1830.0,
      "get_gps_vertical_accuracy": 0.02, "get_gps_horizontal_accuracy": 0.01,
      "get_carrier_solution": 2, "get_gnss_info": {"sats": 12},
    })
    self.assertEqual(self.g.get_gps_coordinates(), (39.7012, -105.2041))
    self.assertEqual(self.g.get_altitude(), 1830.0)
    self.assertEqual(self.g.get_gnss_info(), {"sats": 12})
    self.assertEqual(self.g.get_gps_accuracy(),
                     {"ver_acc": 0.02, "hor_acc": 0.01, "carrier_solution": 2})

  def test_set_enu_origin_logs_and_roundtrips(self):
    with self.assertLogs("gps", level="INFO") as logs:
      self.g.set_enu_origin(39.7012, -105.2041, 1830.0)
    self.assertIn("ENU origin set", logs.output[0])
    self.assertEqual(self.g.get_enu_origin(), (39.7012, -105.2041, 1830.0))

  def test_origin_maps_to_zero(self):
    self.g.set_enu_origin(39.7012, -105.2041, 1830.0)
    e, n, u = self.g.gps_to_xy(39.7012, -105.2041, 1830.0)
    self.assertAlmostEqual(e, 0.0, places=6)
    self.assertAlmostEqual(n, 0.0, places=6)
    self.assertAlmostEqual(u, 0.0, places=6)

  def test_north_offset_maps_to_positive_north(self):
    self.g.set_enu_origin(39.7012, -105.2041, 1830.0)
    # ~1 arc-second of latitude is ~30.9 m north.
    e, n, _ = self.g.gps_to_xy(39.7012 + 1 / 3600, -105.2041, 1830.0)
    self.assertAlmostEqual(e, 0.0, places=3)
    self.assertAlmostEqual(n, 30.87, delta=0.05)

  def test_xy_roundtrip(self):
    self.g.set_enu_origin(39.7012, -105.2041, 1830.0)
    lat, lon, alt = self.g.xy_to_gps(12.5, -7.25, 1.0)
    e, n, u = self.g.gps_to_xy(lat, lon, alt)
    self.assertAlmostEqual(e, 12.5, places=6)
    self.assertAlmostEqual(n, -7.25, places=6)
    self.assertAlmostEqual(u, 1.0, places=6)


if __name__ == "__main__":
  unittest.main()
