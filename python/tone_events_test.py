"""ToneEventClassifier on hand-written frame sequences.

Each sequence is a string of 64 ms frames: H = loud, high tone; L = loud,
low tone; '.' = quiet. They are shaped like the 2026-12-09 recordings
(tone_events.py's docstring)."""
import unittest

from tone_events import COIN, IRON, LOCKED, SHORT, ToneEventClassifier

FRAME_S = 0.064


def run(frames, **kwargs):
  """Feed a frame string (plus enough quiet to close the last event);
  return the events as (kind, start frame, high, low)."""
  classifier = ToneEventClassifier(**kwargs)
  events = []
  for i, f in enumerate(frames + "." * 10):
    score, tone = {"H": (30.0, 20.0), "L": (30.0, -20.0), ".": (1.0, 0.0)}[f]
    event = classifier.feed(i * FRAME_S, score, tone)
    if event:
      events.append((event.kind, round(event.start / FRAME_S), event.high_frames, event.low_frames))
  return events


class ToneEventClassifierTest(unittest.TestCase):

  def test_a_coin_is_mostly_high_tone(self):
    self.assertEqual(run("..HHHHHH"), [(COIN, 2, 6, 0)])

  def test_a_coin_driven_over_opens_with_a_brief_low_tone(self):
    self.assertEqual(run("LLHHHHH"), [(COIN, 0, 5, 2)])

  def test_iron_is_mostly_low_tone_even_with_a_high_tail(self):
    self.assertEqual(run("LLLLLLHHHH"), [(IRON, 0, 4, 6)])

  def test_short_gaps_stay_inside_one_sound(self):
    self.assertEqual(run("HH...HH"), [(COIN, 0, 4, 0)])  # 3 quiet frames
    self.assertEqual(run("HH.....HH"), [(SHORT, 0, 2, 0), (SHORT, 7, 2, 0)])  # 5

  def test_too_little_high_tone_is_a_blip(self):
    self.assertEqual(run("HH"), [(SHORT, 0, 2, 0)])

  def test_high_tone_soon_after_iron_is_locked_out(self):
    """22:22:22 on 2026-12-09: iron, then 200 ms of high tone 0.3 s later."""
    sequence = "LLLLL" + "." * 5 + "HHHHHHH"
    self.assertEqual(run(sequence, lockout_s=1.0), [(IRON, 0, 0, 5), (LOCKED, 10, 7, 0)])
    self.assertEqual(run(sequence, lockout_s=0.0), [(IRON, 0, 0, 5), (COIN, 10, 7, 0)])

  def test_a_coin_after_the_lockout_counts(self):
    sequence = "LLLLL" + "." * 20 + "HHHH"  # 1.3 s after the iron ended
    self.assertEqual(run(sequence, lockout_s=1.0), [(IRON, 0, 0, 5), (COIN, 25, 4, 0)])

  def test_a_brief_low_tone_does_not_start_the_lockout(self):
    """Drive 2 on 2026-12-09: LL, then a coin 0.5 s later."""
    self.assertEqual(run("LL" + "." * 8 + "HHHHH", lockout_s=1.0),
                     [(SHORT, 0, 0, 2), (COIN, 10, 5, 0)])

  def test_a_long_coin_sound_is_called_early(self):
    """The detector beeping on and on over a coin: called a coin at 8 high
    frames (0.5 s), not when the beeping stops, and only once."""
    self.assertEqual(run("H" * 30), [(COIN, 0, 8, 0)])
    self.assertEqual(run("HHHH.HHHH" + "." * 3 + "HHHHH"), [(COIN, 0, 8, 0)])

  def test_a_long_high_tone_right_after_iron_stays_locked(self):
    self.assertEqual(run("LLLLL" + "." * 5 + "H" * 12, lockout_s=1.0),
                     [(IRON, 0, 0, 5), (LOCKED, 10, 12, 0)])

  def test_a_short_low_burst_inside_the_lockout_renews_it(self):
    """222241 at offset 625: iron, a short LLHH inside its lockout, then
    the iron's next burst with a high tail just after the first lockout."""
    sequence = "LLLLL" + "." * 10 + "LLHH" + "." * 5 + "LL.L..HHH.H.H"
    kinds = [e[0] for e in run(sequence, lockout_s=1.0)]
    self.assertNotIn(COIN, kinds)

  def test_a_short_low_burst_outside_any_lockout_does_not_start_one(self):
    self.assertEqual(run("LLHH" + "." * 5 + "HHHHH", lockout_s=1.0),
                     [(SHORT, 0, 2, 2), (COIN, 9, 5, 0)])

  def test_mostly_low_iron_is_not_called_a_coin_early(self):
    self.assertEqual(run("L" * 10 + "H" * 9), [(IRON, 0, 9, 10)])

  def test_a_tie_goes_to_iron(self):
    self.assertEqual(run("LLLHHH"), [(IRON, 0, 3, 3)])

  def test_the_lockout_runs_from_the_end_of_the_iron(self):
    """A long iron sound (1.3 s): high tone 0.5 s after it ends is still
    locked, though it is more than 1 s after the iron started."""
    sequence = "L" * 20 + "." * 8 + "HHHH"
    self.assertEqual(run(sequence, lockout_s=1.0), [(IRON, 0, 0, 20), (LOCKED, 28, 4, 0)])

  def test_margin_decides_which_tone_a_frame_is(self):
    classifier = ToneEventClassifier(margin_db=25.0)  # 20 dB high tone now reads as low
    events = [classifier.feed(i * FRAME_S, 30.0, 20.0) for i in range(4)]
    events += [classifier.feed((4 + i) * FRAME_S, 1.0, 0.0) for i in range(6)]
    kinds = [e.kind for e in events if e]
    self.assertEqual(kinds, [IRON])

  def test_reset_drops_the_sound_in_progress_and_the_lockout(self):
    classifier = ToneEventClassifier(lockout_s=10.0)
    for i, f in enumerate("LLLLL....."):
      classifier.feed(i * FRAME_S, 30.0 if f == "L" else 1.0, -20.0)
    classifier.reset()
    events = [classifier.feed((20 + i) * FRAME_S, *(30.0, 20.0) if f == "H" else (1.0, 0.0))
              for i, f in enumerate("HHHH.....")]
    self.assertEqual([e.kind for e in events if e], [COIN])


if __name__ == "__main__":
  unittest.main()
