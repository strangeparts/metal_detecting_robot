"""Unit tests for the web server's inbound message handlers and send helpers.

web_server_test.py covers _send() and the connect sync. This file covers
the rest of the surface: every socket message handler routes its payload
to the right StateMachine callback (or is a safe no-op when the callback
was never wired), parse_data() tolerates the string-or-dict payloads the
browser sends, and the outbound helpers use the right event names.

Needs python/dev on sys.path for the `arduino` stub package. WebServer
builds the shim's WebUI (a Flask app that binds nothing); the stub below
replaces it before any test sends.

    cd python && dev/.venv/bin/python -m unittest web_server_handlers_test
"""

import json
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


class StubWebUI:

  def __init__(self):
    self.sent = []

  def send_message(self, event, data, sid=None):
    self.sent.append((event, data, sid))


class Recorder:
  """One callable per callback name, each appending to a shared log."""

  def __init__(self, names, returns=None):
    self.log = []
    self.returns = returns or {}
    for n in names:
      setattr(self, n, self._make(n))

  def _make(self, name):
    def cb(*args):
      self.log.append((name,) + args)
      return self.returns.get(name)
    return cb


CALLBACKS = ("set_state_callback", "set_unified_parameters_callback",
             "on_set_path_polygon", "zero_heading_callback", "save_parameters_callback",
             "sync_client_callback", "clear_motion_latch_callback",
             "set_log_level_callback", "get_log_level_callback", "audio_listen_callback",
             "save_audio_clip_callback")


class WiringTest(unittest.TestCase):

  def test_registers_every_inbound_message_and_connect(self):
    ui = mock.Mock()
    with mock.patch.object(web_server, "WebUI", return_value=ui) as ctor:
      server = WebServer(addr="127.0.0.1", port=7001)
    ctor.assert_called_once_with("127.0.0.1", 7001)
    registered = {c.args[0]: c.args[1] for c in ui.on_message.call_args_list}
    self.assertEqual(set(registered), {
      "run_socket_test", "on_set_robot_state", "on_set_unified_parameters",
      "on_set_path_polygon", "on_zero_heading", "on_save_parameters",
      "on_restore_parameters", "on_clear_motion_latch", "on_set_log_level",
      "on_set_audio_listen", "on_save_audio_clip",
    })
    self.assertEqual(registered["on_set_robot_state"], server.on_set_robot_state)
    ui.on_connect.assert_called_once_with(server.on_websocket_connect)
    ui.on_disconnect.assert_called_once_with(server.on_websocket_disconnect)
    self.assertEqual(server.client_count, 0)

  def test_run_threaded_starts_a_daemon_thread_running_the_app(self):
    server = WebServer()
    with mock.patch.object(web_server.threading, "Thread") as thread:
      server.run_threaded()
    thread.assert_called_once_with(target=server.run_app, daemon=True)
    thread.return_value.start.assert_called_once_with()

  def test_run_app_blocks_in_app_run(self):
    with mock.patch.object(web_server.App, "run") as run:
      WebServer().run_app()
    run.assert_called_once_with()


class ParseDataTest(unittest.TestCase):

  def setUp(self):
    self.server = WebServer()

  def test_json_string(self):
    self.assertEqual(self.server.parse_data('{"state": "SCANNING"}'), {"state": "SCANNING"})

  def test_dict_passthrough(self):
    self.assertEqual(self.server.parse_data({"a": 1}), {"a": 1})

  def test_garbage_becomes_empty_dict(self):
    self.assertEqual(self.server.parse_data("not json"), {})
    self.assertEqual(self.server.parse_data(None), {})
    self.assertEqual(self.server.parse_data([1, 2]), {})


class HandlerRoutingTest(unittest.TestCase):

  def setUp(self):
    self.cb = Recorder(CALLBACKS, returns={"set_log_level_callback": "DEBUG",
                                           "get_log_level_callback": "INFO",
                                           "save_audio_clip_callback": {"ok": True}})
    self.server = WebServer(**{n: getattr(self.cb, n) for n in CALLBACKS})
    self.stub = StubWebUI()
    self.server.web_ui = self.stub

  def test_socket_test_replies_to_the_asking_sid(self):
    self.server.on_socket_test("other", {"x": 1})
    self.assertEqual(self.stub.sent, [("test_send_message", "response_data", "other")])

  def test_set_robot_state_from_json_and_dict(self):
    self.server.on_set_robot_state("sid1", json.dumps({"state": "SCANNING"}))
    self.server.on_set_robot_state("sid1", {"state": "STOPPED"})
    self.assertEqual(self.cb.log, [("set_state_callback", "SCANNING"),
                                   ("set_state_callback", "STOPPED")])

  def test_set_robot_state_without_a_state_is_ignored(self):
    with self.assertLogs("web_server", level="WARNING"):
      self.server.on_set_robot_state("sid1", {"nope": 1})
    self.assertEqual(self.cb.log, [])

  def test_unified_parameters_forwarded_parsed(self):
    payload = {"desired_velocity": 0.4, "polygon": [[1, 2]]}
    self.server.on_set_unified_parameters("sid1", json.dumps(payload))
    self.assertEqual(self.cb.log, [("set_unified_parameters_callback", payload)])

  def test_path_polygon_is_passed_raw(self):
    # __init__ stores the callback under the same name as the handler
    # method, so the instance attribute is the callback; the handler the
    # WebUI actually holds is the bound method captured before that.
    WebServer.on_set_path_polygon(self.server, "sid1", "raw-payload")
    self.assertEqual(self.cb.log, [("on_set_path_polygon", "raw-payload")])

  def test_simple_button_handlers(self):
    self.server.on_zero_heading("sid1", {})
    self.server.on_save_parameters("sid1", {})
    self.server.on_clear_motion_latch("sid1", {})
    self.assertEqual([e[0] for e in self.cb.log], [
      "zero_heading_callback", "save_parameters_callback", "clear_motion_latch_callback",
    ])

  def test_save_audio_clip_passes_the_label_and_answers_the_asking_tab(self):
    self.server.on_save_audio_clip("sid1", json.dumps({"label": "motors-on"}))
    self.server.on_save_audio_clip("sid2", {})
    self.assertEqual(self.cb.log, [("save_audio_clip_callback", "motors-on"),
                                   ("save_audio_clip_callback", None)])
    self.assertEqual(self.stub.sent, [("on_audio_clip_saved", {"ok": True}, "sid1"),
                                      ("on_audio_clip_saved", {"ok": True}, "sid2")])

  def test_set_log_level_applies_and_echoes_to_every_tab(self):
    # The handler's level is global, so the echo is a broadcast (sid None).
    self.server.on_set_log_level("sid1", {"level": "debug"})
    self.assertEqual(self.cb.log, [("set_log_level_callback", "debug")])
    self.assertEqual(self.stub.sent, [("on_log_level", {"level": "DEBUG"}, None)])

  def test_set_log_level_unknown_is_warned_not_echoed(self):
    self.cb.returns["set_log_level_callback"] = None
    with self.assertLogs("web_server", level="WARNING") as logs:
      self.server.on_set_log_level("sid1", {"level": "LOUD"})
    self.assertIn("LOUD", logs.output[0])
    self.assertEqual(self.stub.sent, [])

  def test_set_log_level_without_a_level_is_a_no_op(self):
    self.server.on_set_log_level("sid1", {})
    self.server.on_set_log_level("sid1", "garbage")
    self.assertEqual(self.cb.log, [])
    self.assertEqual(self.stub.sent, [])

  def test_connect_syncs_that_client_only(self):
    self.server.on_websocket_connect("sid2")
    self.assertEqual(self.server.client_count, 1)
    self.assertEqual(self.cb.log, [("sync_client_callback", "sid2"), ("get_log_level_callback",)])
    self.assertEqual(self.stub.sent, [("on_log_level", {"level": "INFO"}, "sid2")])

  def test_connect_without_a_level_sends_no_echo(self):
    self.cb.returns["get_log_level_callback"] = None
    self.server.on_websocket_connect("sid2")
    self.assertEqual(self.stub.sent, [])

  def test_disconnect_drops_the_client(self):
    self.server.on_websocket_connect("a")
    self.server.on_websocket_connect("b")
    self.server.on_websocket_disconnect("a")
    self.server.on_websocket_disconnect("never-connected")
    self.assertEqual(self.server.client_count, 1)

  def test_disconnect_stops_that_client_listening(self):
    """A closed tab cannot send Listen off, so the disconnect does it."""
    self.server.on_websocket_disconnect("a")
    self.assertEqual(self.cb.log, [("audio_listen_callback", "a", False)])

  def test_set_audio_listen_from_json_and_dict(self):
    self.server.on_set_audio_listen("s1", '{"enabled": true}')
    self.server.on_set_audio_listen("s2", {"enabled": False})
    self.server.on_set_audio_listen("s3", "garbage")
    self.assertEqual(self.cb.log, [("audio_listen_callback", "s1", True),
                                   ("audio_listen_callback", "s2", False),
                                   ("audio_listen_callback", "s3", False)])

  def test_audio_stream_goes_to_one_client(self):
    self.server.send_audio_stream({"rate": 16000, "pcm": ""}, "s1")
    self.assertEqual(self.stub.sent, [("on_audio_stream", {"rate": 16000, "pcm": ""}, "s1")])

  def test_restore_request_syncs_the_asking_client(self):
    self.server.on_restore_parameters("sid7", {})
    self.assertEqual(self.cb.log, [("sync_client_callback", "sid7")])


class UnwiredCallbacksTest(unittest.TestCase):
  """Every handler is a safe no-op when its callback was never supplied."""

  def setUp(self):
    self.server = WebServer()
    self.stub = StubWebUI()
    self.server.web_ui = self.stub

  def test_handlers_do_not_raise(self):
    self.server.on_websocket_connect("sid1")
    self.server.on_set_robot_state("sid1", {"state": "SCANNING"})
    self.server.on_set_unified_parameters("sid1", {})
    WebServer.on_set_path_polygon(self.server, "sid1", [])
    self.server.on_zero_heading("sid1", {})
    self.server.on_save_parameters("sid1", {})
    self.server.on_restore_parameters("sid1", {})
    self.server.on_clear_motion_latch("sid1", {})
    self.server.on_set_log_level("sid1", {"level": "DEBUG"})
    self.server.on_set_audio_listen("sid1", {"enabled": True})
    self.server.on_websocket_disconnect("sid1")
    self.server.on_save_audio_clip("sid1", {})
    self.assertEqual(self.stub.sent, [])


class OutboundHelpersTest(unittest.TestCase):

  def setUp(self):
    self.server = WebServer()
    self.stub = StubWebUI()
    self.server.web_ui = self.stub

  def sent(self):
    return [(e, d) for e, d, _ in self.stub.sent]

  def test_show_robot_path(self):
    self.server.show_robot_path([[1, 2], [3, 4]])
    self.assertEqual(self.sent(), [("on_receive_generated_path", {"path": [[1, 2], [3, 4]]})])

  def test_show_navigation_debug_drops_none(self):
    self.server.show_navigation_debug({"a": 1, "b": None})
    self.assertEqual(self.sent(), [("on_navigation_debug", {"a": 1})])

  def test_show_enu_origin_coerces_floats(self):
    self.server.show_enu_origin("39.5", -105)
    self.assertEqual(self.sent(), [("on_set_enu_origin",
                                    {"enu_origin_lat": 39.5, "enu_origin_lon": -105.0})])
    self.assertIsInstance(self.stub.sent[0][1]["enu_origin_lon"], float)

  def test_send_parameters_polygon_rejected_and_log_line(self):
    self.server.send_parameters({"config": {"x": 1}})
    self.server.send_polygon_rejected(12000, 5000)
    self.server.send_log_line("<t> [INFO] hi\n")
    self.assertEqual(self.sent(), [
      ("on_restore_parameters", {"config": {"x": 1}}),
      ("on_polygon_rejected", {"estimated_waypoints": 12000, "cap": 5000}),
      ("receive_logs", "<t> [INFO] hi\n"),
    ])

  def test_audio_spectrum_and_clip_events(self):
    self.server.send_audio_spectrum({"rows": []})
    self.server.send_audio_spectrum({"rows": [], "history": True}, sid="s1")
    self.server.send_audio_clip_saved({"ok": False}, sid="s2")
    self.assertEqual(self.stub.sent, [
      ("on_audio_spectrum", {"rows": []}, None),
      ("on_audio_spectrum", {"rows": [], "history": True}, "s1"),
      ("on_audio_clip_saved", {"ok": False}, "s2"),
    ])

  def test_send_config_values_broadcasts_only_those_fields(self):
    # The UI's on_restore_parameters handler sets one form field per key it
    # is given, so a partial payload updates just that field in every tab.
    values = {"heading_correction_deg": -147.3}
    self.server.send_config_values(values)
    self.assertEqual(self.stub.sent, [
      ("on_restore_parameters", {"config_parameters": {"heading_correction_deg": -147.3}}, None),
    ])
    self.assertIsNot(self.stub.sent[0][1]["config_parameters"], values)

  def test_telemetry_broadcasts_and_resync_targets_one_client(self):
    self.server.show_robot_path([])
    self.server.send_log_line("x")
    self.server.show_enu_origin(1, 2)
    self.assertEqual([sid for _, _, sid in self.stub.sent], [None, None, None])
    self.stub.sent.clear()
    self.server.show_robot_path([], sid="s1")
    self.server.send_parameters({}, sid="s1")
    self.server.show_enu_origin(1, 2, sid="s1")
    self.assertEqual([sid for _, _, sid in self.stub.sent], ["s1", "s1", "s1"])


if __name__ == "__main__":
  unittest.main()
