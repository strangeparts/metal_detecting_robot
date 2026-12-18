from arduino.app_bricks.web_ui import WebUI
from arduino.app_utils import App
import json
import logging
import threading

logger = logging.getLogger(__name__)

class WebServer():
  def __init__(self,
               addr="0.0.0.0",
               port=7000,
               set_state_callback=None,
               set_unified_parameters_callback=None,
               on_set_path_polygon=None,
               zero_heading_callback=None,
               manual_drive_callback=None,
               save_parameters_callback=None,
               sync_client_callback=None,
               clear_motion_latch_callback=None,
               set_log_level_callback=None,
               get_log_level_callback=None,
               audio_listen_callback=None,
               save_audio_clip_callback=None):
    self.web_ui = WebUI(addr, port)
    self.web_ui.on_message('run_socket_test', self.on_socket_test)
    self.web_ui.on_message('on_set_robot_state', self.on_set_robot_state)
    self.web_ui.on_message('on_set_unified_parameters', self.on_set_unified_parameters)
    self.web_ui.on_message('on_set_path_polygon', self.on_set_path_polygon)
    self.web_ui.on_message('on_zero_heading', self.on_zero_heading)
    self.web_ui.on_message('on_save_parameters', self.on_save_parameters)
    self.web_ui.on_message('on_restore_parameters', self.on_restore_parameters)
    self.web_ui.on_message('on_clear_motion_latch', self.on_clear_motion_latch)
    self.web_ui.on_message('on_set_log_level', self.on_set_log_level)
    self.web_ui.on_message('on_set_audio_listen', self.on_set_audio_listen)
    self.web_ui.on_message('on_save_audio_clip', self.on_save_audio_clip)
    self.web_ui.on_connect(self.on_websocket_connect)
    self.web_ui.on_disconnect(self.on_websocket_disconnect)
    # Sids of the currently connected clients. This is bookkeeping for the
    # connect/disconnect log lines and client_count only - no send consults
    # it. Telemetry and logs are broadcast, and the runtime delivers a
    # broadcast to whoever is actually there. Both callbacks run on the web
    # server's threadpool threads, so the set needs a lock.
    self._clients = set()
    self._clients_lock = threading.Lock()
    self._t = None

    # Robot Function Callbacks
    self.set_state_callback = set_state_callback
    self.set_unified_parameters_callback = set_unified_parameters_callback
    self.on_set_path_polygon = on_set_path_polygon
    self.zero_heading_callback = zero_heading_callback
    self.manual_drive_callback = manual_drive_callback
    self.save_parameters_callback = save_parameters_callback
    self.sync_client_callback = sync_client_callback
    self.clear_motion_latch_callback = clear_motion_latch_callback
    self.set_log_level_callback = set_log_level_callback
    self.get_log_level_callback = get_log_level_callback
    self.audio_listen_callback = audio_listen_callback
    self.save_audio_clip_callback = save_audio_clip_callback

  @property
  def client_count(self):
    """How many web UI clients are currently connected.

    Diagnostics only. Nothing routes on this: a broadcast with nobody
    connected is a harmless no-op, so sends never need to check it first.
    """
    with self._clients_lock:
      return len(self._clients)

  def run_threaded(self):
    self._t = threading.Thread(target=self.run_app, daemon=True)  # daemon ends with program
    self._t.start()

  def run_app(self):
    #self.web_ui.execute() # Doesnt seem to work
    App.run() # Blocking

  def _send(self, event, data, sid=None):
    """Send `event` to the web UI clients.

    `sid` is passed straight through to WebUI.send_message as the Socket.IO
    room. None - the default - is a broadcast: every connected browser tab
    receives the message, which is what all telemetry and log output wants.
    Passing a sid targets that one client, which is what the connect-time
    resync wants.

    Neither case needs a "is anyone connected?" guard: a broadcast with no
    clients, and a send to a sid that has since disconnected, are both
    silent no-ops in the runtime. Everything the state machine pushes goes
    through here so that a transport error is logged instead of unwinding
    whichever caller happened to be sending - the control loop included.
    """
    try:
      self.web_ui.send_message(event, data, sid)
    except Exception:
      logger.exception("Error sending %s to web client %s", event, sid if sid else "(all)")

  def on_websocket_connect(self, sid):
    with self._clients_lock:
      self._clients.add(sid)
      count = len(self._clients)
    logger.info("Web client connected: %s (%d connected)", sid, count)

    # Push the current config, polygon and path to the new client, and only
    # to it - the other tabs already have this. This is a send-only sync: it
    # must not rebuild anything, because a reconnect can happen mid-scan.
    if self.sync_client_callback:
      self.sync_client_callback(sid)

    # Tell the client what log level the WebSocketLogHandler is currently
    # filtering at, so the level-selector buttons can highlight the right one.
    if self.get_log_level_callback:
      level = self.get_log_level_callback()
      if level is not None:
        self._send('on_log_level', {'level': level}, sid)

  def on_websocket_disconnect(self, sid):
    with self._clients_lock:
      self._clients.discard(sid)
      count = len(self._clients)
    logger.info("Web client disconnected: %s (%d connected)", sid, count)
    # A closed tab cannot say "stop listening", so drop it here or the bot
    # would keep copying audio for nobody.
    if self.audio_listen_callback:
      self.audio_listen_callback(sid, False)

  def parse_data(self, data):
    """Parse incoming data - handle both string and dict"""
    if isinstance(data, str):
      try:
        return json.loads(data)
      except ValueError:
        return {}
    return data if isinstance(data, dict) else {}

  def on_socket_test(self, sid, data):
    logger.debug("socket test from sid=%s data=%s", sid, data)
    self.web_ui.send_message('test_send_message', "response_data", sid)

  def on_set_robot_state(self, sid, data):
    parsed_data = self.parse_data(data)
    state = parsed_data.get("state")
    logger.info("Set robot state: %s", state)
    if state is None:
      logger.warning("on_set_robot_state without a state: %r", data)
      return
    if self.set_state_callback:
      self.set_state_callback(state)

  def on_set_unified_parameters(self, sid, data):
    parsed_data = self.parse_data(data)
    logger.info("Setting unified parameters")
    logger.debug("Unified parameters payload: %s", parsed_data)
    if self.set_unified_parameters_callback:
      self.set_unified_parameters_callback(parsed_data)

  def show_robot_path(self, path = [], sid=None):
    """Send the generated path to the map overlay.

    Broadcast by default - a regenerated path is news to every open tab.
    `sid` sends it to one client, for the connect-time resync.
    """
    logger.debug("Sending path to web interface: %d points", len(path))
    self._send('on_receive_generated_path', {'path': path}, sid)

  def show_robot_position(self, position_data):
    """Send robot position and heading to web interface

    Args:
        position_data (dict): Dictionary containing position and sensor data
            Required: 'loc_lat', 'loc_long'
            Optional: 'heading', 'enu_x', 'enu_y', 'enu_z', 'mag_calibration_status',
                     'rtk_status', 'rtk_accuracy', 'satellite_count', 'signal_strength',
                     'gnss_info', 'pdop', 'hdop', 'vdop'
    """
    # Ensure required fields are present
    if 'loc_lat' not in position_data or 'loc_long' not in position_data:
      raise ValueError("position_data must contain 'loc_lat' and 'loc_long'")

    # Filter out None values and send to web interface
    data = {k: v for k, v in position_data.items() if v is not None}
    self._send('on_set_robot_position', data)

  def show_navigation_debug(self, debug_data):
    """Send navigation debug data to web interface

    Args:
        debug_data (dict): Dictionary containing pre-formatted navigation debug data
    """
    # Filter out None values and send to web interface
    data = {k: v for k, v in debug_data.items() if v is not None}
    self._send('on_navigation_debug', data)

  def show_enu_origin(self, enu_origin_lat, enu_origin_lon, sid=None):
    """Send ENU origin coordinates to web interface for immediate display

    Broadcast by default; `sid` targets one client for the connect-time resync.
    """
    data = {
      'enu_origin_lat': float(enu_origin_lat),
      'enu_origin_lon': float(enu_origin_lon)
    }
    self._send('on_set_enu_origin', data, sid)

  def send_parameters(self, parameters_data, sid=None):
    """Send config parameters + polygon to the client (the on_restore_parameters payload).

    `sid` targets one client, which is what every caller passes: the only
    path here is the connect-time resync. The broadcast default is the
    shape the senders on this class share, not behaviour anything relies
    on - an unsolicited on_restore_parameters overwrites the form in a tab
    someone is editing, which is the same reason the resync stays
    per-client. So an Apply in one tab does not refresh the other tabs'
    forms; they keep showing the old values until they reconnect.
    (send_config_values is the one broadcast, and it carries only the
    fields the server itself just changed.)
    """
    self._send('on_restore_parameters', parameters_data, sid)

  def send_config_values(self, values):
    """Broadcast a few config values the server changed on its own.

    Rides on on_restore_parameters, whose handler sets the form field for
    each key it is given and touches nothing else, so a payload holding
    only `values` updates just those fields. That is safe to broadcast,
    unlike a full resync: it overwrites no one's in-progress edits to other
    fields, and the fields it does overwrite really have changed under
    every tab. Zero Heading uses it so the Heading Correction field shows
    the new value, and a later Apply All does not send the old one back.
    """
    self._send('on_restore_parameters', {'config_parameters': dict(values)})

  def send_audio_levels(self, data, sid=None):
    """Send metal-detector audio level bins for the live audio chart.

    Broadcast by default (the 10 Hz stream from AudioTelemetry); `sid`
    targets one client, for the connect-time history.
    """
    self._send('on_audio_levels', data, sid)

  def send_audio_stream(self, data, sid):
    """Send a block of raw detector audio to one listening client.

    Always targeted: only tabs that pressed Listen get the ~43 KB/s stream.
    """
    self._send('on_audio_stream', data, sid)

  def on_set_audio_listen(self, sid, data):
    enabled = bool(self.parse_data(data).get('enabled'))
    if self.audio_listen_callback:
      self.audio_listen_callback(sid, enabled)

  def send_audio_spectrum(self, data, sid=None):
    """Send metal-detector audio spectra for the web UI spectrogram.

    Broadcast by default (from AudioTelemetry, alongside the levels);
    `sid` targets one client, for the connect-time history.
    """
    self._send('on_audio_spectrum', data, sid)

  def send_audio_clip_saved(self, data, sid=None):
    """Tell the web UI where a saved audio clip went (or why it failed)."""
    self._send('on_audio_clip_saved', data, sid)

  def send_polygon_rejected(self, estimated_waypoints, cap):
    self._send('on_polygon_rejected', {'estimated_waypoints': estimated_waypoints, 'cap': cap})

  def on_set_path_polygon(self, sid, data):
    logger.debug("Path polygon received from sid=%s", sid)
    if self.on_set_path_polygon:
      self.on_set_path_polygon(data)

  def send_log_line(self, line):
    """Push a pre-formatted log line to every connected web UI client.

    Called from the WebSocketLogHandler. The formatter has already added the
    timestamp/level prefix; we just forward the bytes.
    """
    self._send('receive_logs', line)

  def on_zero_heading(self, sid, data):
    logger.info("Zero heading requested")
    if self.zero_heading_callback:
      self.zero_heading_callback()

  def on_save_parameters(self, sid, data):
    logger.info("Save parameters requested")
    if self.save_parameters_callback:
      self.save_parameters_callback()

  def on_restore_parameters(self, sid, data):
    # Kept for clients that still ask on connect. It is a re-sync, not a
    # re-read of the save file: a file restore rebuilds the path and would
    # restart a scan in progress. Answered to the asking client only.
    logger.info("Client re-sync requested by %s", sid)
    if self.sync_client_callback:
      self.sync_client_callback(sid)

  def on_save_audio_clip(self, sid, data):
    """Save the last few seconds of raw detector audio as a WAV on the bot.

    The reply goes to the asking tab only.
    """
    if not self.save_audio_clip_callback:
      return
    label = self.parse_data(data).get('label')
    self.send_audio_clip_saved(self.save_audio_clip_callback(label), sid)

  def on_clear_motion_latch(self, sid, data):
    logger.info("Motion latch clear requested")
    if self.clear_motion_latch_callback:
      self.clear_motion_latch_callback()

  def on_set_log_level(self, sid, data):
    parsed = self.parse_data(data)
    requested = parsed.get('level')
    if not requested or not self.set_log_level_callback:
      return
    applied = self.set_log_level_callback(requested)
    if applied is None:
      logger.warning("Ignoring unknown log level: %s", requested)
      return
    # Echo the applied level back so the active button highlight stays in
    # sync with the level the server actually applied. Broadcast, because
    # the handler's level is global: a change made in one tab changes what
    # every other tab is about to receive.
    self._send('on_log_level', {'level': applied})
    logger.info("Web UI log level set to %s", applied)
