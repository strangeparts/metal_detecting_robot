"""Unit tests for the vacuum relay wrapper.

Needs python/dev on sys.path for the `arduino` stub package that vacuum.py
imports at module load; Bridge.call is patched out, so no test ever reaches
the shim's raise.

    cd python && dev/.venv/bin/python -m unittest vacuum_test
"""

import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "dev"), HERE):
  if path not in sys.path:
    sys.path.insert(0, path)

import vacuum  # noqa: E402
from vacuum import Vacuum  # noqa: E402


class VacuumTest(unittest.TestCase):

  def setUp(self):
    patcher = mock.patch.object(vacuum.Bridge, "call")
    self.bridge = patcher.start()
    self.addCleanup(patcher.stop)

  def relay_calls(self):
    return [c.args for c in self.bridge.call_args_list]

  def test_turn_on_drives_the_relay_high(self):
    v = Vacuum()
    v.turn_on_vacuum()
    self.assertEqual(self.relay_calls(), [("set_relay_state", 1, True)])
    self.assertTrue(v.vacuum_on)

  def test_turn_on_is_idempotent(self):
    v = Vacuum()
    v.turn_on_vacuum()
    v.turn_on_vacuum()
    self.assertEqual(len(self.relay_calls()), 1)

  def test_turn_off_drives_the_relay_low_when_on(self):
    v = Vacuum()
    v.vacuum_on = True
    v.turn_off_vacuum()
    self.assertEqual(self.relay_calls(), [("set_relay_state", 1, False)])
    self.assertFalse(v.vacuum_on)

  def test_unforced_turn_off_short_circuits_when_already_off(self):
    """The behaviour that makes force necessary, pinned so it is a choice."""
    v = Vacuum()
    v.turn_off_vacuum()
    self.assertEqual(self.relay_calls(), [])

  def test_forced_turn_off_drives_the_relay_even_when_believed_off(self):
    """A fresh process after a crash: the relay may still be energized
    while this object believes it is off. Without force the Bridge is
    never called, so the vacuum runs until the next completed search or a
    power cycle - the UI's STOPPED button cannot touch it.
    """
    v = Vacuum()
    self.assertFalse(v.vacuum_on)
    v.turn_off_vacuum(force=True)
    self.assertEqual(self.relay_calls(), [("set_relay_state", 1, False)])
    self.assertFalse(v.vacuum_on)

  def test_forced_turn_off_also_works_when_on(self):
    v = Vacuum()
    v.vacuum_on = True
    v.turn_off_vacuum(force=True)
    self.assertEqual(self.relay_calls(), [("set_relay_state", 1, False)])
    self.assertFalse(v.vacuum_on)

  def test_relay_pin_is_honoured(self):
    v = Vacuum(vacuum_relay_pin=3)
    v.turn_off_vacuum(force=True)
    self.assertEqual(self.relay_calls(), [("set_relay_state", 3, False)])


if __name__ == "__main__":
  unittest.main()
