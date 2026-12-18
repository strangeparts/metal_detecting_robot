"""Local dev shim for arduino.app_bricks.web_ui. Wraps Flask + Flask-SocketIO."""
import os

from flask import Flask, request, send_from_directory
from flask_socketio import SocketIO


def _default_static_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", "..", "..", "..", "assets"))


class WebUI:
    _current = None

    def __init__(self, addr="0.0.0.0", port=7000, static_dir=None):
        self.addr = addr
        # Allow env var override so you can dodge macOS port 7000 (AirPlay).
        self.port = int(os.environ.get("PORT", port))
        self.static_dir = static_dir or _default_static_dir()

        self.app = Flask(__name__, static_folder=self.static_dir, static_url_path="")
        self.socketio = SocketIO(
            self.app, cors_allowed_origins="*", async_mode="threading"
        )

        @self.app.route("/")
        def _index():
            return send_from_directory(self.static_dir, "index.html")

        WebUI._current = self

    @classmethod
    def current(cls):
        return cls._current

    def on_message(self, event, handler):
        def _wrapper(data=None):
            handler(request.sid, data)

        self.socketio.on_event(event, _wrapper)

    def on_connect(self, handler):
        def _wrapper():
            handler(request.sid)

        self.socketio.on_event("connect", _wrapper)

    def on_disconnect(self, handler):
        # flask_socketio hands the disconnect handler a reason; the real
        # brick's callback only ever gets the sid, so swallow it here.
        def _wrapper(reason=None):
            handler(request.sid)

        self.socketio.on_event("disconnect", _wrapper)

    def send_message(self, event, data, sid=None):
        # Mirrors the real brick: the third argument is the Socket.IO room,
        # and no room means broadcast to every connected client.
        if sid:
            self.socketio.emit(event, data, to=sid)
        else:
            self.socketio.emit(event, data)
