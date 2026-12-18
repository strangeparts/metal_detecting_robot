"""Unit tests for the dev shim's Socket.IO fan-out.

python/dev/arduino/app_bricks/web_ui.py stands in for the real
arduino.app_bricks.web_ui.WebUI on a laptop, and it has to mirror the
brick's routing or the harness stops being able to reproduce multi-tab
bugs - which is how the single-client bug this PR fixes survived. The
shim had drifted in exactly two ways: send_message returned early on any
falsy sid instead of broadcasting, and on_disconnect did not exist.

These run against the shim itself through flask_socketio's in-process
test client, so they need no server and no port. Every other test in the
repo substitutes a fake for this file, which is why nothing noticed the
drift.

    cd python && dev/.venv/bin/python -m pytest dev_web_ui_test.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "dev"), HERE):
  if path not in sys.path:
    sys.path.insert(0, path)

from arduino.app_bricks.web_ui import WebUI  # noqa: E402


def _ui():
  """A shim instance that serves nothing - these tests only use its socket."""
  return WebUI(static_dir=os.path.join(HERE, "dev"))


def test_shim_broadcasts_when_no_sid():
  """room=None on the real brick means every client; the shim used to
  read a falsy sid as "nobody" and drop the message instead."""
  ui = _ui()
  a, b = ui.socketio.test_client(ui.app), ui.socketio.test_client(ui.app)
  a.get_received()
  b.get_received()

  ui.send_message("receive_logs", "hello", None)

  assert [m["name"] for m in a.get_received()] == ["receive_logs"]
  assert [m["name"] for m in b.get_received()] == ["receive_logs"]


def test_shim_targets_one_client_when_given_a_sid():
  """The connect-time resync is the one send the other tabs must not see."""
  ui = _ui()
  seen = []
  ui.on_connect(lambda sid: seen.append(sid))
  a, b = ui.socketio.test_client(ui.app), ui.socketio.test_client(ui.app)
  a.get_received()
  b.get_received()

  ui.send_message("on_restore_parameters", {"x": 1}, seen[0])

  assert [m["name"] for m in a.get_received()] == ["on_restore_parameters"]
  assert b.get_received() == []


def test_shim_calls_the_disconnect_handler_with_the_sid():
  """The only check that _wrapper's `reason=None` default is right.

  flask_socketio calls a non-connect handler as handler(*args), and
  python-socketio 5.12+ passes a disconnect reason there - so the default
  argument is load-bearing, and the callback still has to receive the sid
  alone, the way the real brick's on_disconnect(cb(sid)) does.
  """
  ui = _ui()
  seen, gone = [], []
  ui.on_connect(lambda sid: seen.append(sid))
  ui.on_disconnect(lambda sid: gone.append(sid))

  c = ui.socketio.test_client(ui.app)
  c.disconnect()

  assert len(seen) == 1
  assert gone == seen
