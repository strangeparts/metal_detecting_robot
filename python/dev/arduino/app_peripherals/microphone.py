"""No-op shim for arduino.app_peripherals.microphone.

audio_monitor.py imports Microphone at module load. In dev we replace
AudioMonitor entirely with a fake (fakes.FakeAudioMonitor), so this class
is never actually constructed — but the import must succeed.
"""


class Microphone:
    # Mirrors the runtime's shorthand (python-apps-base 0.13), which
    # audio_monitor uses as its default device at import time.
    USB_MIC_1 = "usb:1"
    USB_MIC_2 = "usb:2"

    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "arduino.app_peripherals.microphone.Microphone was constructed "
            "in dev. Use fakes.FakeAudioMonitor instead of AudioMonitor."
        )
