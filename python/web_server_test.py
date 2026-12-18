"""Unit tests for the web server's outbound send path.

Everything StateMachine pushes to the browser goes through _send(), so this
file pins two things. First, what each send is ADDRESSED to: None - a
broadcast reaching every connected tab - for all telemetry and log output,
and a specific sid for the connect-time resync, which is the one thing the
other tabs must not receive. Second, that the web layer stays insulated
from the control loop: a transport that dies mid-send is logged, not raised
into whichever caller happened to be sending.

Needs python/dev on sys.path for the `arduino` stub package web_server
imports at module load. The fake below replaces that shim at construction,
so it also records the connect/disconnect callbacks the server registers -
a test can then fire them the way the runtime's threadpool would.

    cd python && dev/.venv/bin/python -m unittest web_server_test
"""

import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "dev"), HERE):
  if path not in sys.path:
    sys.path.insert(0, path)

import web_server  # noqa: E402
from web_server import WebServer  # noqa: E402


PARAMETERS = {'config_parameters': {'spacing_m': 0.5}, 'polygon_points': []}
PATH = [[39.701, -105.2042], [39.7012, -105.2042]]
POSITION = {'loc_lat': 39.701, 'loc_long': -105.2042}


class FakeWebUI:
  """Stand-in for arduino.app_bricks.web_ui.WebUI.

  Records every send as (event, data, sid) - sid None meaning the runtime's
  room=None, i.e. broadcast - and keeps the callbacks WebServer registers.
  Set `raises` to make a send fail the way a dropped websocket does.
  """

  def __init__(self, addr="0.0.0.0", port=7000):
    self.addr = addr
    self.port = port
    self.sent = []
    self.raises = None
    self.message_handlers = {}
    self.connect_handler = None
    self.disconnect_handler = None

  def on_message(self, event, handler):
    self.message_handlers[event] = handler

  def on_connect(self, handler):
    self.connect_handler = handler

  def on_disconnect(self, handler):
    self.disconnect_handler = handler

  def send_message(self, event, data, room=None):
    self.sent.append((event, data, room))
    if self.raises is not None:
      raise self.raises


class WebServerTestCase(unittest.TestCase):
  """Builds a WebServer on the fake WebUI, with a send-only client sync."""

  def setUp(self):
    patcher = mock.patch.object(web_server, "WebUI", FakeWebUI)
    patcher.start()
    self.addCleanup(patcher.stop)
    self.synced = []
    self.server = WebServer(sync_client_callback=self.sync_client,
                            get_log_level_callback=lambda: "INFO",
                            set_log_level_callback=lambda name: name.upper())
    self.ui = self.server.web_ui

  def sync_client(self, sid=None):
    """Stands in for StateMachine.sync_client_callback: send-only, sid through."""
    self.synced.append(sid)
    self.server.send_parameters(PARAMETERS, sid)
    self.server.show_robot_path(PATH, sid)


class SendTest(WebServerTestCase):

  def test_send_with_no_sid_broadcasts(self):
    """No sid is not "nobody is connected" - it is "everybody". The server
    used to hold one sid and skip the send when it was empty; now the sid
    is the Socket.IO room, room=None fans out to every client, and a
    broadcast with nothing connected is a no-op inside the runtime."""
    self.server._send('on_navigation_debug', {'a': 1})
    self.assertEqual(self.ui.sent, [('on_navigation_debug', {'a': 1}, None)])

  def test_send_addresses_the_given_sid(self):
    self.server._send('on_navigation_debug', {'a': 1}, "abc123")
    self.assertEqual(self.ui.sent, [('on_navigation_debug', {'a': 1}, "abc123")])

  def test_transport_error_is_logged_not_raised(self):
    """A websocket that went away mid-send used to unwind the caller -
    and the caller is often the control loop, mid-tick."""
    self.ui.raises = RuntimeError("socket gone")
    self.server._send('receive_logs', "a log line")
    self.assertEqual(len(self.ui.sent), 1)

  def test_show_robot_position_drops_none_values(self):
    """The filter behind several UI readouts: a key whose value is None
    never reaches the client at all, so the JS sees it as absent rather
    than null."""
    self.server.show_robot_position({
      'loc_lat': 39.701, 'loc_long': -105.2042,
      'audio_level': None, 'audio_alive': True,
    })
    event, data, sid = self.ui.sent[0]
    self.assertEqual(event, 'on_set_robot_position')
    self.assertNotIn('audio_level', data)
    self.assertIs(data['audio_alive'], True)

  def test_show_robot_position_requires_a_position(self):
    with self.assertRaises(ValueError):
      self.server.show_robot_position({'heading': 12.0})


class BroadcastTest(WebServerTestCase):
  """Everything periodic goes to every tab, not just the newest one."""

  def test_position_is_broadcast_to_every_client(self):
    self.server.show_robot_position(POSITION)
    self.assertEqual(self.ui.sent, [('on_set_robot_position', POSITION, None)])

  def test_path_is_broadcast_by_default(self):
    self.server.show_robot_path(PATH)
    self.assertEqual(self.ui.sent, [('on_receive_generated_path', {'path': PATH}, None)])

  def test_log_line_is_broadcast_to_every_client(self):
    self.server.send_log_line("<2026-09-21 12:00:00> [INFO] scanning\n")
    self.assertEqual(self.ui.sent, [
      ('receive_logs', "<2026-09-21 12:00:00> [INFO] scanning\n", None),
    ])

  def test_navigation_debug_is_broadcast_to_every_client(self):
    """Also pins the None filter, the same one show_robot_position uses:
    a key with no value never reaches the client at all."""
    self.server.show_navigation_debug({'cross_track_error': 0.12, 'heading_error': None})
    self.assertEqual(self.ui.sent, [
      ('on_navigation_debug', {'cross_track_error': 0.12}, None),
    ])

  def test_polygon_rejection_is_broadcast_to_every_client(self):
    self.server.send_polygon_rejected(4200, 2000)
    self.assertEqual(self.ui.sent, [
      ('on_polygon_rejected', {'estimated_waypoints': 4200, 'cap': 2000}, None),
    ])

  def test_log_level_change_is_echoed_to_every_client(self):
    """The handler's level is global, so a change made in one tab decides
    what every other tab is about to receive."""
    self.ui.message_handlers['on_set_log_level']("abc123", {'level': 'debug'})
    self.assertEqual(self.ui.sent, [('on_log_level', {'level': 'DEBUG'}, None)])


class ConnectTest(WebServerTestCase):
  """The resync is the one thing addressed to a single client."""

  def test_connect_syncs_the_client_and_echoes_the_log_level(self):
    self.ui.connect_handler("abc123")
    self.assertEqual(self.synced, ["abc123"])
    self.assertEqual(self.ui.sent, [
      ('on_restore_parameters', PARAMETERS, "abc123"),
      ('on_receive_generated_path', {'path': PATH}, "abc123"),
      ('on_log_level', {'level': "INFO"}, "abc123"),
    ])

  def test_restore_request_re_syncs_rather_than_re_reading_the_file(self):
    """A client that still asks on connect gets the send-only sync, sent
    back to it alone. A file restore here would rebuild the path and
    restart a live scan."""
    self.ui.message_handlers['on_restore_parameters']("abc123", {})
    self.assertEqual(self.synced, ["abc123"])
    self.assertEqual(self.ui.sent, [
      ('on_restore_parameters', PARAMETERS, "abc123"),
      ('on_receive_generated_path', {'path': PATH}, "abc123"),
    ])

  def test_a_second_client_does_not_take_over_from_the_first(self):
    """The bug this file exists for: the server kept only the newest sid,
    so opening a phone alongside the laptop froze one of them."""
    self.ui.connect_handler("sid-a")
    self.ui.connect_handler("sid-b")
    self.assertEqual(self.server.client_count, 2)
    self.assertEqual(self.synced, ["sid-a", "sid-b"])

  def test_disconnect_decrements_the_count(self):
    self.ui.connect_handler("sid-a")
    self.ui.connect_handler("sid-b")
    self.ui.disconnect_handler("sid-a")
    self.assertEqual(self.server.client_count, 1)

  def test_telemetry_still_broadcasts_after_a_disconnect(self):
    """The count is bookkeeping; it must not gate or address any send."""
    self.ui.connect_handler("sid-a")
    self.ui.disconnect_handler("sid-a")
    self.ui.sent.clear()
    self.server.show_robot_position(POSITION)
    self.assertEqual(self.ui.sent, [('on_set_robot_position', POSITION, None)])


if __name__ == "__main__":
  unittest.main()
