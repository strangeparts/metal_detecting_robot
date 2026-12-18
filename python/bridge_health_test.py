"""Unit tests for bridge_health: the startup wait and the router-serial heal.

A scripted fake Bridge and a recorded sleep, so nothing waits on a clock.

    cd python && dev/.venv/bin/python -m unittest bridge_health_test
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "dev"), HERE):
  if path not in sys.path:
    sys.path.insert(0, path)

import bridge_health  # noqa: E402
from bridge_health import PROBE_METHOD, ROUTER_SERIAL_PORT  # noqa: E402

CLOSE = ("$/serial/close", ROUTER_SERIAL_PORT)
OPEN = ("$/serial/open", ROUTER_SERIAL_PORT)
PROBE = (PROBE_METHOD,)


class ScriptedBridge:
  """Answers the probe from a script; records every call in order.

  Each script entry is an exception to raise or a value to return; once the
  script runs out the probe succeeds. `healed_by_reopen` makes the probe
  time out until the serial port has been reopened.
  """

  def __init__(self, script=(), healed_by_reopen=False, reopen_raises=None):
    self.script = list(script)
    self.healed_by_reopen = healed_by_reopen
    self.reopen_raises = reopen_raises
    self.reopened = False
    self.calls = []

  def call(self, name, *args, timeout=None):
    self.calls.append((name,) + args)
    if name.startswith("$/serial/"):
      if self.reopen_raises is not None:
        raise self.reopen_raises
      if name == "$/serial/open":
        self.reopened = True
      return True
    if self.healed_by_reopen and not self.reopened:
      raise TimeoutError("timed out")
    if self.script:
      step = self.script.pop(0)
      if isinstance(step, Exception):
        raise step
      return step
    return "{}"


class WaitForBridgeTest(unittest.TestCase):

  def setUp(self):
    self.sleeps = []

  def wait(self, bridge, **kwargs):
    return bridge_health.wait_for_bridge(bridge=bridge, sleep=self.sleeps.append, **kwargs)

  def test_healthy_bridge_returns_at_once_without_sleeping(self):
    bridge = ScriptedBridge()
    self.assertEqual(self.wait(bridge), 1)
    self.assertEqual(bridge.calls, [PROBE])
    self.assertEqual(self.sleeps, [])

  def test_stuck_router_is_reopened_after_three_timeouts_and_recovers(self):
    bridge = ScriptedBridge(healed_by_reopen=True)
    self.assertEqual(self.wait(bridge), 4)
    self.assertEqual(bridge.calls, [PROBE, PROBE, PROBE, CLOSE, OPEN, PROBE])
    self.assertEqual(len(self.sleeps), 3)

  def test_fewer_than_three_timeouts_does_not_reopen(self):
    """A booting MCU times out once or twice; reopening the port then would
    drop the registration it is in the middle of."""
    bridge = ScriptedBridge(script=[TimeoutError("t"), TimeoutError("t")])
    self.assertEqual(self.wait(bridge), 3)
    self.assertNotIn(CLOSE, bridge.calls)

  def test_method_not_available_waits_but_never_reopens(self):
    not_ready = RuntimeError("method get_gnss_info not available (2)")
    bridge = ScriptedBridge(script=[not_ready] * 6)
    self.assertEqual(self.wait(bridge), 7)
    self.assertNotIn(CLOSE, bridge.calls)

  def test_a_non_timeout_error_resets_the_timeout_count(self):
    script = [TimeoutError("t"), TimeoutError("t"), RuntimeError("not available"),
              TimeoutError("t"), TimeoutError("t")]
    bridge = ScriptedBridge(script=script)
    self.assertEqual(self.wait(bridge), 6)
    self.assertNotIn(CLOSE, bridge.calls)

  def test_max_attempts_gives_up_and_returns_zero(self):
    bridge = ScriptedBridge(script=[RuntimeError("not available")] * 10)
    self.assertEqual(self.wait(bridge, max_attempts=4), 0)
    self.assertEqual(bridge.calls, [PROBE] * 4)

  def test_a_failed_reopen_is_logged_and_the_wait_carries_on(self):
    bridge = ScriptedBridge(script=[TimeoutError("t")] * 3, reopen_raises=RuntimeError("no socket"))
    self.assertEqual(self.wait(bridge), 4)
    self.assertEqual(bridge.calls, [PROBE, PROBE, PROBE, CLOSE, PROBE])


class ReopenRouterSerialTest(unittest.TestCase):

  def test_closes_then_opens_the_mcu_port(self):
    bridge = ScriptedBridge()
    self.assertTrue(bridge_health.reopen_router_serial(bridge))
    self.assertEqual(bridge.calls, [CLOSE, OPEN])

  def test_returns_false_when_the_router_refuses(self):
    bridge = ScriptedBridge(reopen_raises=RuntimeError("no socket"))
    self.assertFalse(bridge_health.reopen_router_serial(bridge))


if __name__ == "__main__":
  unittest.main()
