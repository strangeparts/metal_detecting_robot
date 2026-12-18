"""Logging configuration for the metal detecting bot.

Routes all logging to two destinations:
  - stdout (so logs still appear in the terminal / journald)
  - the connected web UI client, via WebSocketLogHandler

Modules use a standard module-level logger:

    import logging
    logger = logging.getLogger(__name__)
    logger.info("...")

Per-tick chatter (navigation/timer output) goes through logger.debug() so it
stays out of the default INFO stream but can be re-enabled per-module with
LOG_LEVEL=DEBUG (or by tuning a specific logger).
"""

import logging
import os
import sys
import threading


LOG_FORMAT = "<%(asctime)s> [%(levelname)s] %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_CONSOLE_MARKER = "_metal_bot_console"
_WEBSOCKET_MARKER = "_metal_bot_websocket"

# Third-party libraries that use stdlib logging and would otherwise drown out
# the bot's own DEBUG output (or, in the WebSocketLogHandler case, recurse
# into the websocket transport itself).
_NOISY_LOGGERS = (
  "socketio",
  "engineio",
  "werkzeug",
  "urllib3",
  "asyncio",
)

# Module-level handle to the websocket handler so set_websocket_level() can
# adjust it at runtime from the web UI.
_websocket_handler = None


def _level_from_env(default=logging.INFO):
  name = os.environ.get("LOG_LEVEL", "").strip().upper()
  if not name:
    return default
  return getattr(logging, name, default)


def _quiet_third_party_loggers():
  """Pin noisy third-party libraries to WARNING so they don't follow our level."""
  for name in _NOISY_LOGGERS:
    logging.getLogger(name).setLevel(logging.WARNING)


def configure_console_logging(level=None):
  """Install a stdout StreamHandler on the root logger (idempotent).

  The root logger is pinned to DEBUG so individual handlers can filter
  independently - e.g. the web UI can crank to DEBUG while stdout stays at
  INFO. The configured level is applied to the console handler itself.
  """
  resolved = level if level is not None else _level_from_env()

  root = logging.getLogger()
  root.setLevel(logging.DEBUG)

  _quiet_third_party_loggers()

  for h in root.handlers:
    if getattr(h, _CONSOLE_MARKER, False):
      h.setLevel(resolved)
      return

  handler = logging.StreamHandler(sys.stdout)
  setattr(handler, _CONSOLE_MARKER, True)
  handler.setLevel(resolved)
  handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
  root.addHandler(handler)


class WebSocketLogHandler(logging.Handler):
  """Forward formatted log records to the connected web UI client.

  Guards against handler recursion: if web_ui.send_message (or anything it
  calls - socketio/engineio internals likely use stdlib logging) emits a log
  record, it bubbles back up to the root logger and re-enters emit(). The
  thread-local flag breaks that cycle.
  """

  def __init__(self, web_server):
    super().__init__()
    self.web_server = web_server
    self._reentrant = threading.local()

  def emit(self, record):
    if getattr(self._reentrant, "active", False):
      return
    self._reentrant.active = True
    try:
      line = self.format(record) + "\n"
      self.web_server.send_log_line(line)
    except Exception:
      self.handleError(record)
    finally:
      self._reentrant.active = False


def attach_websocket_handler(web_server, level=None):
  """Attach a WebSocketLogHandler to the root logger (idempotent per server)."""
  global _websocket_handler

  root = logging.getLogger()
  for h in root.handlers:
    if getattr(h, _WEBSOCKET_MARKER, False):
      _websocket_handler = h
      return h

  handler = WebSocketLogHandler(web_server)
  setattr(handler, _WEBSOCKET_MARKER, True)
  handler.setLevel(level if level is not None else _level_from_env())
  handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
  root.addHandler(handler)
  _websocket_handler = handler
  return handler


def set_websocket_level(level_name):
  """Update the live WebSocketLogHandler's filter level from a level name.

  Called by the web UI when the user clicks a log-level button. Returns the
  level name that was actually applied (so the server can echo it back to
  the client), or None if no handler is attached or the name is unknown.
  """
  if _websocket_handler is None:
    return None
  level = getattr(logging, str(level_name).upper(), None)
  if not isinstance(level, int):
    return None
  _websocket_handler.setLevel(level)
  return logging.getLevelName(level)


def get_websocket_level():
  """Return the current websocket handler level name, or None if not attached."""
  if _websocket_handler is None:
    return None
  return logging.getLevelName(_websocket_handler.level)
