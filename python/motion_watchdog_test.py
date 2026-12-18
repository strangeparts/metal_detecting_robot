"""Unit tests for MotionWatchdog.

Uses an injected clock so the grace periods are exercised deterministically
instead of by sleeping.
"""

import unittest

from motion_watchdog import MotionWatchdog


HEALTHY = {
  "do_gps": True,
  "do_imu": True,
  "imu_dead": False,
  "fix_t": 3,
  "acc": 0.02,
  "pvt_age_ms": 210,
}


class FakeClock:

  def __init__(self):
    self.t = 1000.0

  def __call__(self):
    return self.t

  def advance(self, seconds):
    self.t += seconds


class MotionWatchdogTest(unittest.TestCase):

  def setUp(self):
    self.clock = FakeClock()
    self.wd = MotionWatchdog(time_fn=self.clock)

  def tick(self, pose_valid=True, **overrides):
    gnss = dict(HEALTHY)
    gnss.update(overrides)
    self.wd.update(pose_valid=pose_valid, gnss_data=gnss)

  # --- healthy baseline ------------------------------------------------

  def test_healthy_permits_everything(self):
    self.tick()
    assert self.wd.motion_allowed
    assert self.wd.autonomy_allowed
    assert self.wd.reason is None

  # --- pose -------------------------------------------------------------

  def test_brief_pose_loss_is_tolerated(self):
    """A dropped tick must not halt the robot; that is what the grace is for."""
    self.tick(pose_valid=False)
    self.clock.advance(0.5)  # under the 1.0s default grace
    self.tick(pose_valid=False)
    assert self.wd.autonomy_allowed

  def test_sustained_pose_loss_inhibits_autonomy(self):
    self.tick(pose_valid=False)
    self.clock.advance(1.5)
    self.tick(pose_valid=False)
    assert not self.wd.autonomy_allowed
    assert self.wd.reason == "no valid pose"

  def test_pose_loss_does_not_block_manual_recovery(self):
    """Manual jogging uses no GNSS, so losing position must not strand it."""
    self.tick(pose_valid=False)
    self.clock.advance(5.0)
    self.tick(pose_valid=False)
    assert not self.wd.autonomy_allowed
    assert self.wd.motion_allowed

  def test_pose_recovery_clears_the_fault(self):
    self.tick(pose_valid=False)
    self.clock.advance(2.0)
    self.tick(pose_valid=False)
    assert not self.wd.autonomy_allowed
    self.tick(pose_valid=True)
    assert self.wd.autonomy_allowed
    assert self.wd.reason is None

  def test_grace_restarts_after_a_good_tick(self):
    """A single good tick must reset the timer, not leave it accumulating."""
    self.tick(pose_valid=False)
    self.clock.advance(0.9)
    self.tick(pose_valid=True)      # recovers
    self.clock.advance(0.9)
    self.tick(pose_valid=False)     # bad again, but only just
    assert self.wd.autonomy_allowed

  # --- IMU latch --------------------------------------------------------

  def test_wedged_imu_latches_all_motion_off(self):
    self.tick(imu_dead=True)
    assert not self.wd.motion_allowed
    assert not self.wd.autonomy_allowed
    assert "wedged" in self.wd.reason

  def test_imu_latch_survives_the_flag_clearing(self):
    """A wedged BNO085 needs a power cycle; a flag flicker must not re-arm."""
    self.tick(imu_dead=True)
    self.tick(imu_dead=False)
    self.clock.advance(60.0)
    self.tick(imu_dead=False)
    assert not self.wd.motion_allowed

  def test_uninitialised_imu_latches(self):
    self.tick(do_imu=False)
    assert not self.wd.motion_allowed

  def test_reset_latch_restores_motion(self):
    self.tick(imu_dead=True)
    assert not self.wd.motion_allowed
    self.wd.reset_latch()
    self.tick()
    assert self.wd.motion_allowed
    assert self.wd.autonomy_allowed

  # --- accuracy ---------------------------------------------------------

  def test_accuracy_within_limit_is_fine(self):
    self.tick(acc=0.25)
    self.clock.advance(10.0)
    self.tick(acc=0.25)
    assert self.wd.autonomy_allowed

  def test_accuracy_threshold_is_half_a_metre(self):
    """Pins the 0.50m default: 0.45m (the DGNSS plateau on P041) must be
    allowed, 0.55m must not."""
    self.tick(acc=0.45)
    self.clock.advance(10.0)
    self.tick(acc=0.45)
    assert self.wd.autonomy_allowed
    self.tick(acc=0.55)
    self.clock.advance(4.0)
    self.tick(acc=0.55)
    assert not self.wd.autonomy_allowed
    assert "accuracy" in self.wd.reason

  def test_sustained_bad_accuracy_inhibits_autonomy(self):
    """Threshold is 0.5m (relaxed from 0.3m on 2026-09-14: the nearest RTK
    base is 47km out, so DGNSS-grade ~0.45m is the best the bot gets)."""
    self.tick(acc=0.60)
    self.clock.advance(4.0)
    self.tick(acc=0.60)
    assert not self.wd.autonomy_allowed
    assert "accuracy" in self.wd.reason

  def test_momentary_accuracy_spike_is_tolerated(self):
    self.tick(acc=0.60)
    self.clock.advance(1.0)
    self.tick(acc=0.02)
    assert self.wd.autonomy_allowed

  # --- fix type ---------------------------------------------------------

  def test_fix_type_4_is_acceptable(self):
    """4 is GNSS+dead-reckoning, which still carries a position."""
    self.tick(fix_t=4)
    self.clock.advance(10.0)
    self.tick(fix_t=4)
    assert self.wd.autonomy_allowed

  def test_fix_type_5_is_rejected(self):
    """5 is time-only: no position at all, despite being the highest code."""
    self.tick(fix_t=5)
    self.clock.advance(4.0)
    self.tick(fix_t=5)
    assert not self.wd.autonomy_allowed

  def test_no_fix_inhibits_autonomy(self):
    self.tick(fix_t=0)
    self.clock.advance(4.0)
    self.tick(fix_t=0)
    assert not self.wd.autonomy_allowed

  # --- staleness --------------------------------------------------------

  def test_stale_gnss_inhibits_autonomy(self):
    self.tick(pvt_age_ms=3000)
    self.clock.advance(3.0)
    self.tick(pvt_age_ms=3000)
    assert not self.wd.autonomy_allowed
    assert "gnss_stale" in self.wd.reason

  # --- missing data must not fabricate faults ---------------------------

  def test_empty_gnss_payload_does_not_latch(self):
    """A malformed Bridge response means 'not told', never 'faulted'."""
    self.wd.update(pose_valid=True, gnss_data={})
    self.clock.advance(30.0)
    self.wd.update(pose_valid=True, gnss_data={})
    assert self.wd.motion_allowed
    assert self.wd.autonomy_allowed

  def test_none_gnss_payload_does_not_crash(self):
    self.wd.update(pose_valid=True, gnss_data=None)
    assert self.wd.motion_allowed

  # --- enable/disable ---------------------------------------------------

  def test_disabled_watchdog_permits_everything(self):
    wd = MotionWatchdog({"failsafe_enabled": False}, time_fn=self.clock)
    wd.update(pose_valid=False, gnss_data={"imu_dead": True})
    assert wd.motion_allowed
    assert wd.autonomy_allowed

  def test_string_false_disables(self):
    """set_unified_parameters_callback can deliver booleans as strings."""
    wd = MotionWatchdog({"failsafe_enabled": "false"}, time_fn=self.clock)
    assert not wd.enabled

  def test_numeric_zero_disables(self):
    """...and as floats, since that callback pushes values through float()."""
    wd = MotionWatchdog({"failsafe_enabled": 0.0}, time_fn=self.clock)
    assert not wd.enabled

  def test_unrecognised_string_keeps_failsafe_on(self):
    """Fail safe: an unparseable value must not silently disable protection."""
    wd = MotionWatchdog({"failsafe_enabled": "yes please"}, time_fn=self.clock)
    assert wd.enabled

  def test_thresholds_are_configurable(self):
    wd = MotionWatchdog(
      {"failsafe_max_pos_err_m": 1.0, "failsafe_acc_grace_s": 0.0},
      time_fn=self.clock)
    wd.update(pose_valid=True, gnss_data=dict(HEALTHY, acc=0.5))
    assert wd.autonomy_allowed
    wd.update(pose_valid=True, gnss_data=dict(HEALTHY, acc=1.5))
    assert not wd.autonomy_allowed

  # --- status -----------------------------------------------------------

  def test_status_reports_faults(self):
    self.tick(pose_valid=False)
    self.clock.advance(2.0)
    self.tick(pose_valid=False)
    st = self.wd.status()
    assert st["autonomy_allowed"] is False
    assert st["motion_allowed"] is True
    assert st["failsafe_latched"] is False
    assert "pose" in st["failsafe_faults"]


if __name__ == "__main__":
  unittest.main()
