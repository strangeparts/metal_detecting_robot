"""Unit tests for logging_setup.py.

These touch the process-wide root logger, so every test snapshots the root
handlers and level in setUp and restores them in tearDown - otherwise a
leaked WebSocketLogHandler would forward every later test's log lines to
a dead stub. The module-level _websocket_handler handle is reset the same
way.

    cd python && dev/.venv/bin/python -m unittest logging_setup_test
"""

import logging
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
  sys.path.insert(0, HERE)

import logging_setup  # noqa: E402
from logging_setup import WebSocketLogHandler  # noqa: E402


class StubWebServer:

  def __init__(self, raises=None, log_on_send=None):
    self.lines = []
    self.raises = raises
    self.log_on_send = log_on_send

  def send_log_line(self, line):
    if self.log_on_send is not None:
      # Mimic socketio internals logging during the send.
      logging.getLogger("engineio.server").warning(self.log_on_send)
      logging.getLogger("metal.inner").warning(self.log_on_send)
    self.lines.append(line)
    if self.raises is not None:
      raise self.raises


class LoggingSetupTestBase(unittest.TestCase):

  def setUp(self):
    root = logging.getLogger()
    self._saved_handlers = list(root.handlers)
    self._saved_level = root.level
    self._saved_noisy = {n: logging.getLogger(n).level for n in logging_setup._NOISY_LOGGERS}
    self._saved_ws = logging_setup._websocket_handler
    root.handlers = []
    # configure_console_logging() pins the root to DEBUG on the bot; the
    # websocket tests attach without it, so do the same here or INFO
    # records never reach any handler.
    root.setLevel(logging.DEBUG)
    logging_setup._websocket_handler = None
    self.env = mock.patch.dict(os.environ, {}, clear=False)
    self.env.start()
    os.environ.pop("LOG_LEVEL", None)

  def tearDown(self):
    self.env.stop()
    root = logging.getLogger()
    root.handlers = self._saved_handlers
    root.setLevel(self._saved_level)
    for n, lvl in self._saved_noisy.items():
      logging.getLogger(n).setLevel(lvl)
    logging_setup._websocket_handler = self._saved_ws

  def console_handlers(self):
    return [h for h in logging.getLogger().handlers
            if getattr(h, logging_setup._CONSOLE_MARKER, False)]

  def ws_handlers(self):
    return [h for h in logging.getLogger().handlers
            if getattr(h, logging_setup._WEBSOCKET_MARKER, False)]


class LevelFromEnvTest(LoggingSetupTestBase):

  def test_default_when_unset_or_blank(self):
    self.assertEqual(logging_setup._level_from_env(), logging.INFO)
    os.environ["LOG_LEVEL"] = "   "
    self.assertEqual(logging_setup._level_from_env(default=logging.ERROR), logging.ERROR)

  def test_parses_name_case_insensitively(self):
    os.environ["LOG_LEVEL"] = " debug "
    self.assertEqual(logging_setup._level_from_env(), logging.DEBUG)

  def test_unknown_name_falls_back_to_default(self):
    os.environ["LOG_LEVEL"] = "LOUD"
    self.assertEqual(logging_setup._level_from_env(), logging.INFO)


class ConsoleLoggingTest(LoggingSetupTestBase):

  def test_installs_one_stdout_handler_at_env_level(self):
    os.environ["LOG_LEVEL"] = "WARNING"
    logging_setup.configure_console_logging()
    handlers = self.console_handlers()
    self.assertEqual(len(handlers), 1)
    self.assertEqual(handlers[0].level, logging.WARNING)
    self.assertIs(handlers[0].stream, sys.stdout)
    self.assertEqual(logging.getLogger().level, logging.DEBUG)

  def test_explicit_level_wins_over_env(self):
    os.environ["LOG_LEVEL"] = "WARNING"
    logging_setup.configure_console_logging(level=logging.DEBUG)
    self.assertEqual(self.console_handlers()[0].level, logging.DEBUG)

  def test_second_call_updates_level_instead_of_adding(self):
    logging_setup.configure_console_logging(level=logging.INFO)
    first = self.console_handlers()[0]
    logging_setup.configure_console_logging(level=logging.ERROR)
    self.assertEqual(self.console_handlers(), [first])
    self.assertEqual(first.level, logging.ERROR)

  def test_third_party_loggers_pinned_to_warning(self):
    for n in logging_setup._NOISY_LOGGERS:
      logging.getLogger(n).setLevel(logging.DEBUG)
    logging_setup.configure_console_logging()
    for n in logging_setup._NOISY_LOGGERS:
      self.assertEqual(logging.getLogger(n).level, logging.WARNING, n)

  def test_format(self):
    logging_setup.configure_console_logging(level=logging.INFO)
    record = logging.LogRecord("m", logging.INFO, "f", 1, "hello %s", ("world",), None)
    line = self.console_handlers()[0].format(record)
    self.assertRegex(line, r"^<\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}> \[INFO\] hello world$")


class WebSocketHandlerTest(LoggingSetupTestBase):

  def test_forwards_formatted_line_with_newline(self):
    server = StubWebServer()
    logging_setup.attach_websocket_handler(server, level=logging.INFO)
    logging.getLogger("metal.test").info("hit at %d", 3)
    self.assertEqual(len(server.lines), 1)
    self.assertTrue(server.lines[0].endswith("[INFO] hit at 3\n"))

  def test_records_below_level_are_dropped(self):
    server = StubWebServer()
    logging_setup.attach_websocket_handler(server, level=logging.WARNING)
    logging.getLogger("metal.test").info("quiet")
    self.assertEqual(server.lines, [])

  def test_attach_is_idempotent_and_records_handle(self):
    a = logging_setup.attach_websocket_handler(StubWebServer())
    b = logging_setup.attach_websocket_handler(StubWebServer())
    self.assertIs(a, b)
    self.assertEqual(self.ws_handlers(), [a])
    self.assertIs(logging_setup._websocket_handler, a)

  def test_attach_default_level_from_env(self):
    os.environ["LOG_LEVEL"] = "ERROR"
    h = logging_setup.attach_websocket_handler(StubWebServer())
    self.assertEqual(h.level, logging.ERROR)

  def test_reentrant_log_during_send_does_not_recurse(self):
    server = StubWebServer(log_on_send="from inside send")
    logging_setup.attach_websocket_handler(server, level=logging.DEBUG)
    logging.getLogger("metal.test").info("outer")
    # Only the outer record reached the socket; the two emitted mid-send were
    # swallowed by the re-entrancy guard rather than recursing.
    self.assertEqual(len(server.lines), 1)
    self.assertIn("outer", server.lines[0])
    # And the guard was released afterwards.
    logging.getLogger("metal.test").info("again")
    self.assertEqual(len(server.lines), 2)

  def test_transport_error_goes_to_handleError_not_caller(self):
    server = StubWebServer(raises=ConnectionError("socket gone"))
    handler = logging_setup.attach_websocket_handler(server, level=logging.DEBUG)
    with mock.patch.object(handler, "handleError") as he:
      logging.getLogger("metal.test").info("boom")  # must not raise
    he.assert_called_once()
    self.assertFalse(getattr(handler._reentrant, "active", False))

  def test_direct_construction(self):
    server = StubWebServer()
    h = WebSocketLogHandler(server)
    h.setFormatter(logging.Formatter("%(message)s"))
    h.emit(logging.LogRecord("m", logging.INFO, "f", 1, "x", (), None))
    self.assertEqual(server.lines, ["x\n"])


class WebSocketLevelTest(LoggingSetupTestBase):

  def test_none_when_no_handler_attached(self):
    self.assertIsNone(logging_setup.set_websocket_level("DEBUG"))
    self.assertIsNone(logging_setup.get_websocket_level())

  def test_sets_level_by_name_and_echoes_it(self):
    h = logging_setup.attach_websocket_handler(StubWebServer(), level=logging.INFO)
    self.assertEqual(logging_setup.set_websocket_level("debug"), "DEBUG")
    self.assertEqual(h.level, logging.DEBUG)
    self.assertEqual(logging_setup.get_websocket_level(), "DEBUG")

  def test_unknown_or_non_level_name_is_rejected(self):
    h = logging_setup.attach_websocket_handler(StubWebServer(), level=logging.INFO)
    self.assertIsNone(logging_setup.set_websocket_level("VERBOSE"))
    # `logging.Formatter` is an attribute of the module but not an int level.
    self.assertIsNone(logging_setup.set_websocket_level("Formatter"))
    self.assertEqual(h.level, logging.INFO)


if __name__ == "__main__":
  unittest.main()
