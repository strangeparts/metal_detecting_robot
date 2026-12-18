from arduino.app_utils import Bridge
import logging
import socket
import threading
import time
import base64
import queue
import pymap3d

logger = logging.getLogger(__name__)

blacklist_types = [  # These RTCM messages are not used by the GPS and are blocked for bandwidth
    1007, 1008, 1033,        # Antenna/receiver descriptors
    1042, 1044, 1045, 1046,  # SBAS / QZSS / NavIC
    1002, 1004, 1012,        # Legacy observation formats
    1029, 1030, 1031, 1032,  # Network / reference messages
    1013,                    # System parameters, no correction content
    1107,                    # SBAS MSM7 - the F9P does not use SBAS for RTK
  ]

# Log every Nth leaky-bucket drop rather than each one. See frames_dropped.
DROP_LOG_EVERY = 100

# How often the reader thread logs its stream counters (frames ok, CRC
# failures, resync bytes, chunking) at INFO. The counters are cumulative.
STATS_LOG_INTERVAL_S = 60.0

# RTCM3 framing: 0xD3 preamble, 6 reserved bits that must be zero, a 10-bit
# payload length, the payload, then a 24-bit CRC-24Q over everything before it.
RTCM_PREAMBLE = 0xD3
RTCM_HEADER_LEN = 3
RTCM_CRC_LEN = 3

# CRC-24Q generator polynomial (Qualcomm), as specified by RTCM 10403.
CRC24Q_POLY = 0x1864CFB


def _make_crc24q_table():
  table = []
  for i in range(256):
    crc = i << 16
    for _ in range(8):
      crc <<= 1
      if crc & 0x1000000:
        crc ^= CRC24Q_POLY
    table.append(crc & 0xFFFFFF)
  return table


_CRC24Q_TABLE = _make_crc24q_table()


def crc24q(data) -> int:
  """Return the CRC-24Q of `data` (initial value 0), as used by RTCM3 frames."""
  crc = 0
  for b in data:
    crc = ((crc << 8) & 0xFFFFFF) ^ _CRC24Q_TABLE[((crc >> 16) ^ b) & 0xFF]
  return crc


class ChunkedDecoder:
  """
  Incremental decoder for an HTTP/1.1 `Transfer-Encoding: chunked` body.

  NTRIP 2.0 casters may send the RTCM stream chunked: each chunk is a hex
  length line, CRLF, that many data bytes, CRLF. Fed raw into the RTCM
  framer, those length lines and CRLFs land inside whatever frame the chunk
  boundary splits. feed() strips them and returns only body bytes, in order,
  however the socket happens to cut the stream.

  A malformed size line or a missing CRLF after a chunk means the decoder has
  lost sync with the chunk framing, which it cannot recover from inside the
  stream, so feed() raises ValueError and the caller reconnects.
  """

  # A size line is a few hex digits plus an optional extension. Anything
  # this long without a newline is not chunked framing.
  MAX_SIZE_LINE = 256

  def __init__(self):
    self._state = "size"  # size -> data -> data_crlf -> size ... -> done
    self._line = bytearray()
    self._crlf = b""
    self._remaining = 0
    self._new_chunk = False
    # Data chunks seen (the terminating zero-size chunk is not counted).
    self.chunks = 0
    # True once the zero-size last chunk arrived: the caster ended the body.
    self.finished = False

  def feed(self, data):
    """
    Decode the next slice of the raw body.

    Returns
    -------
    list[tuple[bool, bytes]]
        Body pieces in order. The bool is True when the piece is the first
        data of a new chunk, so the caller can tell where chunk boundaries
        fall relative to its own framing.
    """
    out = []
    i = 0
    n = len(data)
    while i < n and self._state != "done":
      if self._state == "size":
        j = data.find(b"\n", i)
        if j == -1:
          self._line += data[i:]
          if len(self._line) > self.MAX_SIZE_LINE:
            raise ValueError("chunk size line too long")
          break
        self._line += data[i:j]
        i = j + 1
        line = bytes(self._line).rstrip(b"\r")
        self._line.clear()
        size_field = line.split(b";", 1)[0].strip()
        # Plain hex digits only: int(x, 16) also accepts a sign, "0x" and
        # underscores, and a negative size would never drain.
        if not size_field or size_field.strip(b"0123456789abcdefABCDEF"):
          raise ValueError(f"bad chunk size line {line[:40]!r}")
        size = int(size_field, 16)
        if size == 0:
          self._state = "done"
          self.finished = True
          break
        self.chunks += 1
        self._remaining = size
        self._new_chunk = True
        self._state = "data"
      elif self._state == "data":
        take = min(self._remaining, n - i)
        out.append((self._new_chunk, bytes(data[i:i + take])))
        self._new_chunk = False
        i += take
        self._remaining -= take
        if self._remaining == 0:
          self._crlf = b""
          self._state = "data_crlf"
      else:  # data_crlf
        need = 2 - len(self._crlf)
        self._crlf += bytes(data[i:i + need])
        i += need
        if len(self._crlf) == 2:
          if self._crlf != b"\r\n":
            raise ValueError(f"missing CRLF after chunk data, got {self._crlf!r}")
          self._state = "size"
    return out


class RTCMFramer:
  """
  Incremental RTCM3 frame parser that verifies each frame's CRC-24Q.

  feed() returns only frames whose CRC checks out. A candidate preamble whose
  reserved bits are set, or whose CRC fails, is treated as a false sync: one
  byte is skipped and the scan resumes at the next 0xD3, so a stray 0xD3
  inside garbage or a corrupted frame can never swallow the real frames that
  follow it. The buffer never holds more than one maximal frame (1029 bytes)
  plus the latest read, so it needs no clamp.

  Counters (cumulative; reset() keeps them):
  - frames_ok: frames that passed the CRC.
  - crc_failures: candidate frames dropped on a CRC mismatch. A corrupted
    real frame counts here, and so can a false 0xD3 sync in junk.
  - resync_bytes_skipped: bytes discarded while hunting for a preamble.
  """

  def __init__(self):
    self._buf = bytearray()
    self.frames_ok = 0
    self.crc_failures = 0
    self.resync_bytes_skipped = 0

  @property
  def in_frame(self):
    """True while a partial frame is buffered, waiting for more bytes."""
    return len(self._buf) > 0

  def reset(self):
    """Drop any buffered partial frame, e.g. on reconnect. Counters stay."""
    self._buf.clear()

  def feed(self, data):
    """Append `data` and return every complete, CRC-valid frame now available."""
    buf = self._buf
    buf += data
    frames = []
    while True:
      start = buf.find(RTCM_PREAMBLE)
      if start == -1:
        self.resync_bytes_skipped += len(buf)
        buf.clear()
        break
      if start:
        self.resync_bytes_skipped += start
        del buf[:start]
      if len(buf) < RTCM_HEADER_LEN:
        break
      if buf[1] & 0xFC:
        # Reserved bits set: not a frame header.
        self.resync_bytes_skipped += 1
        del buf[:1]
        continue
      length = ((buf[1] & 0x03) << 8) | buf[2]
      total = RTCM_HEADER_LEN + length + RTCM_CRC_LEN
      if len(buf) < total:
        break
      body_end = total - RTCM_CRC_LEN
      if crc24q(buf[:body_end]) == int.from_bytes(buf[body_end:total], "big"):
        frames.append(bytes(buf[:total]))
        del buf[:total]
        self.frames_ok += 1
      else:
        self.crc_failures += 1
        self.resync_bytes_skipped += 1
        logger.debug("[RTCMClient] RTCM CRC mismatch on a %d-byte frame, resyncing", total)
        del buf[:1]
    return frames


class RTCMClient:
  """
  NTRIP RTCM stream client that connects to an NTRIP caster, retrieves RTCM correction
  data, and sends it to an Arduino bridge for GPS correction. The client operates in a
  background thread and queues messages for main-thread processing.

  The client automatically handles:
  - TCP connection and authentication to an NTRIP caster.
  - De-chunking the body when an NTRIP 2.0 caster answers with
    `Transfer-Encoding: chunked`.
  - Parsing complete RTCM frames (based on the 0xD3 preamble and 10-bit length field)
    and dropping any whose CRC-24Q does not match, resyncing on the next 0xD3.
  - Filtering (blacklisting) specific RTCM message types to save bandwidth.
  - Reconnection logic in case of network or socket errors.

  Attributes
  ----------
  host : str
      NTRIP caster hostname or IP address.
  port : int
      TCP port of the NTRIP caster (default 2101).
  mount : str
      Mount point string identifying the desired RTCM data stream.
  user : str
      Username for NTRIP authentication.
  password : str
      Password for NTRIP authentication.
  chunk_size : int
      Maximum byte size per RTCM message chunk sent to the bridge.
  reconnect_secs : float
      Delay between reconnection attempts in seconds.
  sock_timeout : float
      Socket timeout duration for read operations in seconds.
  user_agent : str
      Custom User-Agent string for the HTTP header.
  blacklist_types : set[int] or None
      Optional set of RTCM message types to ignore (blocklisted).
  connected : bool
      Whether the client is currently connected to the caster.
  bytes_seen : int
      Total number of bytes received during the current connection.
  chunked : bool
      Whether the current connection's body is `Transfer-Encoding: chunked`.
  framer : RTCMFramer
      Frame parser; holds the frames_ok / crc_failures / resync_bytes_skipped
      counters.
  chunks_seen : int
      HTTP chunks decoded since start.
  chunk_splits_mid_frame : int
      Chunk boundaries that fell inside an RTCM frame. Each of these would
      have corrupted that frame had the chunk header been left in the stream.
  frames_blacklisted : int
      CRC-valid frames dropped because their type is blacklisted.
  """

  def __init__(self, host, mount, user, password,
               port=2101, chunk_size=230, blacklist_types=None,
               reconnect_secs=5.0, sock_timeout=5.0, user_agent="NTRIP pyclient"):
    """
    Initialize an RTCMClient instance and prepare its background thread.

    Parameters
    ----------
    host : str
        NTRIP caster hostname or IP address.
    mount : str
        Mount point name of the desired RTCM stream.
    user : str
        NTRIP username.
    password : str
        NTRIP password.
    port : int, optional
        Caster TCP port, default is 2101.
    chunk_size : int, optional
        Number of bytes per message chunk (default 230).
    blacklist_types : list[int] or None, optional
        RTCM message types to ignore.
    reconnect_secs : float, optional
        Reconnection delay in seconds after a failure (default 5.0).
    sock_timeout : float, optional
        Socket read timeout in seconds (default 5.0).
    user_agent : str, optional
        HTTP User-Agent string for NTRIP request.
    """
    self.host = host
    self.port = int(port)
    self.mount = mount
    self.user = user
    self.password = password
    self.chunk_size = int(chunk_size)
    self.reconnect_secs = float(reconnect_secs)
    self.sock_timeout = float(sock_timeout)
    self.user_agent = user_agent
    self.blacklist_types = set(blacklist_types) if blacklist_types else None

    # NTRIP usually delivers ~6-10 RTCM frames per 1Hz epoch in a single
    # burst, so the queue can spike well above the steady-state size when a
    # message arrives mid-tick. Sized for ~10s of backlog: the 50-slot queue
    # dropped ~11% of P041's frames on the bot, and a dropped frame breaks the
    # whole MSM epoch for the receiver.
    self._msg_queue = queue.Queue(maxsize=100)

    self.latest_bytes = None
    self.last_update = 0.0
    self.connected = False
    self.bytes_seen = 0
    # Frames the leaky bucket has thrown away since start. Logged on the
    # first drop and then every DROP_LOG_EVERY drops, not per frame: a
    # backlog that lasts minutes would otherwise push ~8 warnings a second
    # into the log and the web UI.
    self.frames_dropped = 0

    self.chunked = False
    self.framer = RTCMFramer()
    self.chunks_seen = 0
    self.chunk_splits_mid_frame = 0
    self.frames_blacklisted = 0
    self._last_stats_log = None

    self._lock = threading.Lock()
    self._stop = threading.Event()
    self._t = threading.Thread(target=self._run, daemon=True)

  def start(self):
    """
    Start the background thread that manages the NTRIP connection.

    Returns
    -------
    RTCMClient
        The client instance itself (for chaining).
    """
    self._t.start()
    return self

  def stop(self):
    """
    Signal the background thread to stop gracefully.

    Notes
    -----
    Call `join()` after `stop()` to wait for thread termination.
    """
    self._stop.set()

  def join(self, timeout=None):
    """
    Wait for the background thread to finish.

    Parameters
    ----------
    timeout : float or None, optional
        Maximum wait time in seconds. If None, wait indefinitely.
    """
    self._t.join(timeout)

  def _send_chunks(self, msg: bytes, msg_type: int):
    """
    Split an RTCM message into smaller chunks and enqueue them for bridge transmission.

    Parameters
    ----------
    msg : bytes
        Complete RTCM frame (including preamble, payload, and CRC).
    msg_type : int
        RTCM message type identifier.

    Notes
    -----
    The message is split into chunks no larger than `chunk_size`, and the resulting
    list of chunks is added to a queue for processing by `process_queue()`.
    """
    total_len = len(msg)
    num_chunks = (total_len + self.chunk_size - 1) // self.chunk_size
    chunks = []
    chunks = [msg[i:i + self.chunk_size] for i in range(0, len(msg), self.chunk_size)]

    try:
      # Each queue entry: (msg_type, [chunk1, chunk2, ...])
      self._msg_queue.put_nowait((msg_type, chunks))
    except queue.Full:
      # Leaky bucket: drop the oldest frame to make room for the newest.
      # RTCM corrections have a short useful lifespan (~1 s), so keeping the
      # freshest frame is strictly better than keeping a stale one. put_nowait
      # and get_nowait are individually atomic, so the only race here is with
      # the consumer draining concurrently - in which case one side got the
      # slot first, and we harmlessly drop this one frame.
      self.frames_dropped += 1
      if self.frames_dropped == 1 or self.frames_dropped % DROP_LOG_EVERY == 0:
        logger.warning("[RTCMClient] message queue full, dropping oldest frame "
                       "(%d dropped since start)", self.frames_dropped)
      try:
        self._msg_queue.get_nowait()
        self._msg_queue.put_nowait((msg_type, chunks))
      except (queue.Empty, queue.Full):
        pass

  def process_queue(self, timeout=5, time_budget_s=0.1):
    """
    Send queued RTCM messages to the bridge, bounded by a wall-clock budget.

    This should be called regularly from the main thread to transmit pending
    RTCM messages to the GPS receiver via the `Bridge` interface. RTCM
    frames must be sent atomically (all chunks of a single frame followed
    by a commit), and previously this method drained the entire queue
    every tick - up to ~240ms per tick, which starved the Arduino MCU loop
    so badly that it only iterated a few times a second and couldn't keep
    its lat/long cache fresh.

    NTRIP delivers ~6-10 frames in a burst once per second. Draining
    everything pending until a wall-clock budget is exhausted keeps the
    per-tick cost bounded (typically <100ms even on a backlog) while
    letting bursts clear within 1-2 ticks. Anything that doesn't fit in
    the queue is dropped at the producer (leaky bucket), but RTCM
    corrections decay quickly enough that an oldest-frame drop is fine.

    Parameters
    ----------
    timeout : int or float, optional
        Timeout in seconds for each bridge call (default 5).
    time_budget_s : float, optional
        Soft wall-clock cap on total time spent draining in one call. The
        budget is checked before each frame, so a call with anything queued
        always sends at least one whole frame, and can overrun the budget by
        up to one frame.

    Exceptions during transmission are caught and logged to avoid blocking.
    """
    deadline = time.monotonic() + time_budget_s
    try:
      while time.monotonic() < deadline and not self._msg_queue.empty():
        msg_type, chunks = self._msg_queue.get_nowait()
        for chunk in chunks:
          try:
            Bridge.call("send_rtcm_chunk", chunk, timeout=timeout)
          except Exception:
            logger.exception("Error in send_rtcm_chunk bridge call")

        try:
          if not Bridge.call("commit_rtcm_message", timeout=timeout):
            logger.warning("RTCM commit returned False")
        except Exception:
          logger.exception("Error in commit_rtcm_message bridge call")

        self._msg_queue.task_done()
    except Exception:
      logger.exception("[RTCMClient] process_queue error")

  def _connect(self):
    """
    Establish a TCP connection to the NTRIP caster and complete the HTTP handshake.

    Returns
    -------
    socket.socket
        A configured socket object ready to receive RTCM stream data.

    Raises
    ------
    RuntimeError
        If the connection or HTTP handshake fails.

    Notes
    -----
    Uses Basic authentication gotten from EarthScope.org
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(10)
    s.connect((self.host, self.port))
    auth = base64.b64encode(f"{self.user}:{self.password}".encode("ascii")).decode("ascii")
    req = (
      f"GET /{self.mount} HTTP/1.1\r\n"
      f"Host: {self.host}\r\n"
      f"Ntrip-Version: Ntrip/2.0\r\n"
      f"User-Agent: {self.user_agent}\r\n"
      f"Authorization: Basic {auth}\r\n"
      f"Connection: keep-alive\r\n\r\n"
    )
    s.sendall(req.encode("ascii"))

    # Read headers
    header = b""
    while b"\r\n\r\n" not in header:
      bch = s.recv(1)
      if not bch:
        raise RuntimeError("Caster closed before headers")
      header += bch

    if (b"200" not in header) and (b"ICY 200" not in header):
      raise RuntimeError(f"NTRIP handshake failed:\n{header.decode('latin1','ignore')}")

    # NTRIP 2.0 casters may frame the stream with HTTP chunked encoding; an
    # NTRIP 1.0 "ICY 200 OK" reply never does. EarthScope recommends 2.0, so
    # keep asking for it and de-chunk when the caster says so. The response
    # headers carry nothing secret, so log them: they are the record of what
    # the caster actually sent.
    self.chunked = self._is_chunked(header)
    logger.info("[RTCMClient] connected to %s:%d/%s (chunked=%s): %s",
                self.host, self.port, self.mount, self.chunked,
                " | ".join(header.decode("latin1", "replace").strip().split("\r\n")))

    s.settimeout(self.sock_timeout)
    return s

  @staticmethod
  def _is_chunked(header: bytes) -> bool:
    """True if the HTTP response header declares Transfer-Encoding: chunked."""
    for line in header.split(b"\r\n")[1:]:
      name, sep, value = line.partition(b":")
      if sep and name.strip().lower() == b"transfer-encoding":
        if b"chunked" in value.lower():
          return True
    return False

  def stats(self):
    """Return the stream counters as a dict (cumulative since start)."""
    return {
      "frames_ok": self.framer.frames_ok,
      "crc_failures": self.framer.crc_failures,
      "resync_bytes_skipped": self.framer.resync_bytes_skipped,
      "frames_blacklisted": self.frames_blacklisted,
      "frames_dropped": self.frames_dropped,
      "chunked": self.chunked,
      "chunks_seen": self.chunks_seen,
      "chunk_splits_mid_frame": self.chunk_splits_mid_frame,
    }

  def _maybe_log_stats(self):
    """Log stats() at INFO at most once per STATS_LOG_INTERVAL_S."""
    now = time.monotonic()
    if self._last_stats_log is None:
      self._last_stats_log = now
      return
    if now - self._last_stats_log < STATS_LOG_INTERVAL_S:
      return
    self._last_stats_log = now
    st = self.stats()
    logger.info("[RTCMClient] RTCM stats: frames ok %d, CRC fail %d, resync bytes skipped %d, "
                "blacklisted %d, queue drops %d, chunked %s, chunks %d (split mid-frame %d)",
                st["frames_ok"], st["crc_failures"], st["resync_bytes_skipped"],
                st["frames_blacklisted"], st["frames_dropped"], st["chunked"],
                st["chunks_seen"], st["chunk_splits_mid_frame"])

  @staticmethod
  def _parse_rtcm_type(msg: bytes) -> int:
    """
    Extract the 12-bit RTCM message type from a complete RTCM frame.

    Parameters
    ----------
    msg : bytes
        Complete RTCM frame starting with 0xD3.

    Returns
    -------
    int
        RTCM message type ID, or -1 if the frame is too short.
    """
    if len(msg) < 6:
      return -1
    b1 = msg[3]
    b2 = msg[4]
    return ((b1 << 4) | (b2 >> 4)) & 0x0FFF

  def _run(self):
    """
    Internal thread loop that handles data reception, message parsing, and reconnection.

    Notes
    -----
    - Continuously receives data from the caster, de-chunking it first when
      the caster declared `Transfer-Encoding: chunked`.
    - Detects complete RTCM messages using the 0xD3 preamble and message length field,
      and drops any whose CRC-24Q fails (see RTCMFramer).
    - Filters messages based on `blacklist_types`.
    - Enqueues valid messages for main-thread processing.
    - Automatically reconnects on any socket or parsing errors.
    """
    while not self._stop.is_set():
      s = None
      try:
        self.chunked = False
        s = self._connect()
        self.connected = True
        self.bytes_seen = 0
        self.framer.reset()
        dechunker = ChunkedDecoder() if self.chunked else None

        while not self._stop.is_set():
          data = s.recv(4096)
          if not data:
            raise RuntimeError("Caster closed connection")

          self.bytes_seen += len(data)

          # Scan for complete RTCM messages
          if dechunker is None:
            frames = self.framer.feed(data)
          else:
            frames = []
            for starts_chunk, piece in dechunker.feed(data):
              if starts_chunk:
                self.chunks_seen += 1
                if self.framer.in_frame:
                  self.chunk_splits_mid_frame += 1
              frames.extend(self.framer.feed(piece))

          for msg in frames:
            msg_type = self._parse_rtcm_type(msg)
            if self.blacklist_types and msg_type in self.blacklist_types:
              #print("Block blacklisted packet")
              self.frames_blacklisted += 1
              continue

            self._send_chunks(msg, msg_type)

          self._maybe_log_stats()

          if dechunker is not None and dechunker.finished:
            raise RuntimeError("Caster ended the chunked stream")

      except Exception:
        logger.exception("[RTCMClient] Error")
        self.connected = False
        time.sleep(self.reconnect_secs)
      finally:
        if s:
          try:
            s.close()
          except Exception:
            pass


class GPS:
  """
  High-level GPS management class that integrates with an RTCM client to provide
  real-time correction data and retrieve precise GPS information via the Arduino bridge.

  Attributes
  ----------
  rtcm_client : RTCMClient
      Instance managing the RTCM stream connection.
  lat_0 : float
      Reference latitude for ENU coordinate conversion.
  long_0 : float
      Reference longitude for ENU coordinate conversion.
  h_0 : float
      Reference heading (IMU orientation) for ENU coordinate conversion.
  """
  def __init__(self, rtcm_user, rtcm_password):
    """
    Initialize the GPS interface and start the RTCM client.

    Parameters
    ----------
    rtcm_user : str
        Username for NTRIP authentication.
    rtcm_password : str
        Password for NTRIP authentication.
    """
    self.lat_0 = 90  # Initial coordinates and heading
    self.long_0 = 0
    self.h_0 = -1
    self.rtcm_client = RTCMClient(host="ntrip.earthscope.org", mount="P041_RTCM3P3",
                                  chunk_size=230, blacklist_types = blacklist_types,
                                  user=rtcm_user, password=rtcm_password).start()

  def process_rtcm_queue(self, time_budget_s=0.1):
    """
    Send queued RTCM messages to the GPS device, within a time budget.

    Parameters
    ----------
    time_budget_s : float, optional
        Soft wall-clock cap for this call; see RTCMClient.process_queue().

    Notes
    -----
    Should be called on every control tick, including ticks where a motion
    driver is running: the receiver drops RTK after its correction timeout
    (60 s by default), and a search sequence runs for minutes.
    """
    self.rtcm_client.process_queue(time_budget_s=time_budget_s)

  def get_gps_coordinates(self):
    """
    Retrieve the current GPS coordinates from the Arduino bridge.

    Returns
    -------
    tuple[float, float]
        A tuple containing (latitude, longitude) in decimal degrees.
    """
    gps_lat = Bridge.call("get_latitude")
    gps_long = Bridge.call("get_longitude")
    return gps_lat, gps_long

  def get_gps_accuracy(self):
    """
    Returns the accuracy and carrier solution
    
    var_acc and hor_acc are the 1 sigma estimate in meters
    
    The Carrier solution is an integer between 0 and 2
    0 = No RTK fix (couple meters of precision)
    1 = RTK Float (tens of centimeters of precision)
    2 = RTK Fixed (couple centimeters of precision)
    """
    return {
      "ver_acc": Bridge.call("get_gps_vertical_accuracy"),
      "hor_acc": Bridge.call("get_gps_horizontal_accuracy"),
      "carrier_solution": Bridge.call("get_carrier_solution"),
    }


  def get_altitude(self):
    """
    Get the current altitude from the GPS device.

    Returns
    -------
    float
        Altitude above mean sea level (in meters).
    """
    altitude = Bridge.call("get_altitude")
    return altitude

  def get_gnss_info(self):
    """Return comprehensive GNSS debugging information"""
    return Bridge.call("get_gnss_info")

  def gps_to_xy(self, gps_lat, gps_long, gps_alt):
    """
    Convert GPS coordinates to local ENU (East-North-Up) coordinates.

    Parameters
    ----------
    gps_lat : float
        Current GPS latitude in decimal degrees.
    gps_long : float
        Current GPS longitude in decimal degrees.
    gps_alt : float
        Current altitude in meters.

    Returns
    -------
    tuple[float, float, float]
        Tuple of (east, north, altitude) coordinates in meters relative to the
        initial reference point.
    """
    east, north, altitude = pymap3d.enu.geodetic2enu(
      gps_lat, gps_long, gps_alt,
      self.lat_0, self.long_0, self.h_0
    )
    return east, north, altitude


  def xy_to_gps(self, east, north, altitude):
    """
    Convert local ENU (East-North-Up) coordinates back to GPS coordinates.

    Parameters
    ----------
    east : float
        East coordinate in meters relative to the initial reference point.
    north : float
        North coordinate in meters relative to the initial reference point.
    altitude : float
        Altitude (Up) coordinate in meters relative to the initial reference point.

    Returns
    -------
    tuple[float, float, float]
        Tuple of (latitude, longitude, altitude) in decimal degrees and meters.
    """
    gps_lat, gps_long, gps_alt = pymap3d.enu.enu2geodetic(
      east, north, altitude,
      self.lat_0, self.long_0, self.h_0
    )
    return gps_lat, gps_long, gps_alt

  def set_enu_origin(self, lat, lon, alt):
    """
    Set the ENU (East-North-Up) coordinate system origin.
    
    Parameters
    ----------
    lat : float
        Reference latitude in decimal degrees.
    lon : float
        Reference longitude in decimal degrees.
    alt : float
        Reference altitude in meters.
        
    Notes
    -----
    This method allows manual setting of the ENU coordinate system origin,
    which is used for all GPS coordinate conversions. This is useful when
    you want to establish a specific reference point for your coordinate
    system rather than using the first GPS reading.
    """
    self.lat_0 = lat
    self.long_0 = lon
    self.h_0 = alt
    logger.info("ENU origin set to: lat=%.6f, lon=%.6f, alt=%.2fm", lat, lon, alt)

  def get_enu_origin(self):
    """
    Get the current ENU origin coordinates.
    
    Returns
    -------
    tuple[double, double, double]
        Tuple of (latitude, longitude, altitude) for the ENU origin.
    """
    return self.lat_0, self.long_0, self.h_0