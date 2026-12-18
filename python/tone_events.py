"""Tell a coin from iron by the whole sound the metal detector makes.

The detector plays a high tone over non-ferrous metal and a low tone over
iron (audio_spectrum.tone_ratio_db). Judging that 125 ms chunk by chunk was
not enough: on 2026-12-09, with the robot driving over a coin on the
ground, the coin's beeps lasted only 1-2 chunks and often opened with a
brief low "grunt", while iron sometimes played its high tone for 200 ms
right after its low tone. Per 64 ms FFT frame (H = high tone, L = low):

  iron, waved under the coil    LLLLLLHHHH ... LLLLL  LLL  HHHHHHH
  coin on the ground, driving   LLHHHHH          LH   HHHHHHHHH

What separates them is the balance over the whole sound. So loud frames
are grouped into events (joined across short gaps), and each event is
judged when it ends: mostly high tone is a coin, mostly low tone is iron,
and a high-tone event starting soon after an iron event is the iron's
tail. A sound that keeps going (the detector beeping on and on over a coin)
is called a coin as soon as it has early_high_frames of mostly high tone,
rather than when it finally ends. Across the five recordings of 2026-12-09 at four chunk alignments,
this got every coin and rejected every iron pass and every quiet or
motors-only stretch.
"""
from typing import NamedTuple, Optional

COIN = "coin"
IRON = "iron"
SHORT = "short"    # too few high-tone frames: a blip
LOCKED = "locked"  # high tone, but too soon after iron


class ToneEvent(NamedTuple):
  kind: str
  start: float
  end: float
  high_frames: int
  low_frames: int


class ToneEventClassifier:
  """Groups loud frames into events and labels each one as it ends.

  Args:
    threshold_db: A frame is loud when its beep_line_score exceeds this.
    margin_db: A loud frame is high tone when its tone_ratio_db exceeds
      this, low tone otherwise.
    gap_frames: Quiet frames an event may contain; one more ends it.
    min_high_frames: High-tone frames a coin needs (fewer is a blip).
    min_low_frames: Low-tone frames an iron event needs to start the
      lockout. A coin's brief low edge (2 frames) stays under it.
    lockout_s: After an iron event ends, a high-tone event starting
      within this long is the iron's, not a coin.
    early_high_frames: A sound still going is called a coin once it has
      this many high-tone frames and more high than low (and is not locked
      out). Its end then reports nothing more.
  """

  def __init__(self, threshold_db=7.0, margin_db=0.0, gap_frames=4, min_high_frames=3,
               min_low_frames=3, lockout_s=1.0, early_high_frames=8):
    self.threshold_db = float(threshold_db)
    self.margin_db = float(margin_db)
    self.gap_frames = int(gap_frames)
    self.min_high_frames = int(min_high_frames)
    self.min_low_frames = int(min_low_frames)
    self.lockout_s = float(lockout_s)
    self.early_high_frames = int(early_high_frames)
    self.reset()

  def reset(self):
    self._event = None  # [start, end, high, low] of the event in progress
    self._decided = False  # the event in progress was already called a coin
    self._quiet = 0
    self._lock_until = float("-inf")

  def feed(self, t, score_db, tone_db) -> Optional[ToneEvent]:
    """Take one frame at time t; return the event it closed, if any."""
    if score_db > self.threshold_db:
      if self._event is None:
        self._event = [t, t, 0, 0]
      self._event[2 if tone_db > self.margin_db else 3] += 1
      self._event[1] = t
      self._quiet = 0
      start, end, high, low = self._event
      if (not self._decided and high >= max(self.early_high_frames, self.min_high_frames)
          and high > low and start > self._lock_until):
        self._decided = True
        return ToneEvent(COIN, start, end, high, low)
      return None
    if self._event is None:
      return None
    self._quiet += 1
    if self._quiet <= self.gap_frames:
      return None
    return self._close()

  def _close(self):
    start, end, high, low = self._event
    decided, self._decided = self._decided, False
    self._event = None
    self._quiet = 0
    if decided:
      return None  # reported as a coin while it was still going
    if low >= high:
      if low < self.min_low_frames:
        # Too little low tone to start a lockout, but inside one it is
        # more of the same iron: renew it. On 2026-12-09 (222241) a short
        # LLHH mid-way through an iron pass let the lockout lapse 0.25 s
        # before the iron's next, high-tailed burst.
        if start <= self._lock_until:
          self._lock_until = end + self.lockout_s
        return ToneEvent(SHORT, start, end, high, low)
      self._lock_until = end + self.lockout_s
      return ToneEvent(IRON, start, end, high, low)
    if high < self.min_high_frames:
      return ToneEvent(SHORT, start, end, high, low)
    if start <= self._lock_until:
      return ToneEvent(LOCKED, start, end, high, low)
    return ToneEvent(COIN, start, end, high, low)
