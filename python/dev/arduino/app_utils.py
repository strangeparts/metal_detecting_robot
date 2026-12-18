"""Local dev shim for arduino.app_utils. Provides App and a no-op Bridge."""
from arduino.app_bricks.web_ui import WebUI


class App:
    @classmethod
    def run(cls):
        ui = WebUI.current()
        if ui is None:
            raise RuntimeError("WebUI has not been instantiated")
        print(f"[dev server] http://{ui.addr}:{ui.port}/")
        ui.socketio.run(
            ui.app,
            host=ui.addr,
            port=ui.port,
            allow_unsafe_werkzeug=True,
        )


class Bridge:
    """No-op stand-in for arduino.app_utils.Bridge.

    The real Bridge marshals calls to the Arduino microcontroller. In dev we
    don't construct any hardware class that actually calls Bridge — the fakes
    in python/dev/fakes.py replace Sensors/Vacuum/GPS/VESCController — but the
    hardware modules still import Bridge at module load time, so we need a
    class that's importable.
    """

    @staticmethod
    def call(*args, **kwargs):
        raise RuntimeError(
            "arduino.app_utils.Bridge.call was invoked in dev. Something "
            "imported a real hardware class instead of using the fakes."
        )
