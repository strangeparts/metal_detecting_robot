"""Unit tests for the process entry point.

Only the SIGTERM wiring is covered here: it is the half of the
stop-the-motors-on-exit chain that lives outside StateMachine, and
StateMachine's own half (run()'s finally) is pinned in state_machine_test.

Needs python/dev on sys.path for the `arduino` stub package that main's
imports pull in transitively. main() itself is never run to completion -
it sleeps 15 s and constructs real hardware - so the tests below stop it
at its first side effect.

    cd python && dev/.venv/bin/python -m unittest main_test
"""

import os
import signal
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "dev"), HERE):
  if path not in sys.path:
    sys.path.insert(0, path)

import main  # noqa: E402


class StopHere(Exception):
  """Sentinel: unwinds main() once it has done the part under test."""


class SigtermHandlerTest(unittest.TestCase):

  def setUp(self):
    # Every test here installs a handler on the real process. Put the
    # previous disposition back so a later test (or the runner itself)
    # doesn't inherit ours.
    previous = signal.getsignal(signal.SIGTERM)
    self.addCleanup(signal.signal, signal.SIGTERM, previous)

  def test_handler_raises_system_exit(self):
    """`arduino-app-cli app stop` sends SIGTERM. Python's default
    disposition exits without unwinding - and as PID 1 in a container it
    ignores the signal outright - so StateMachine.run()'s finally, the
    only thing that stops the motors on the way out, never runs."""
    with self.assertRaises(SystemExit) as caught:
      main._exit_on_sigterm(signal.SIGTERM, None)
    self.assertEqual(caught.exception.code, 0)

  def test_main_installs_the_handler_before_it_blocks(self):
    """The registration has to happen before main()'s 15 s startup sleep:
    a stop issued during startup is exactly when an operator is most
    likely to send one, and a handler installed after the sleep would
    leave that window on the default disposition."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)

    def first_side_effect_after_registration():
      raise StopHere

    with mock.patch.object(main.logging_setup, "configure_console_logging",
                           first_side_effect_after_registration):
      with self.assertRaises(StopHere):
        main.main()

    self.assertIs(signal.getsignal(signal.SIGTERM), main._exit_on_sigterm)


if __name__ == "__main__":
  unittest.main()
