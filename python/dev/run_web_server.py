"""Run the metal-detecting-bot web UI on a dev laptop.

Constructs the real StateMachine with fake hardware so all controller logic
(path generation, parameter handling, restore flow, telemetry) comes from
the production code path unchanged.

Usage:
    cd python/dev
    pip install -r requirements.txt
    python run_web_server.py                  # serves on :7000
    PORT=7001 python run_web_server.py        # override port

Note: macOS Control Center (AirPlay Receiver) squats on port 7000 by default.
Either disable it in System Settings > General > AirDrop & Handoff, or set PORT.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.abspath(os.path.join(HERE, ".."))

# Make the `arduino` stub package and the real `state_machine` importable.
# These have to stay at module scope - the imports below depend on them.
sys.path.insert(0, HERE)
sys.path.insert(0, PYTHON_DIR)

from fakes import (  # noqa: E402
    FakeAudioMonitor,
    FakeGPS,
    FakeSensors,
    FakeVacuum,
    FakeVESCController,
)
import logging_setup  # noqa: E402
from state_machine import StateMachine  # noqa: E402


def main():
    # Configure stdout logging before constructing anything: matches the
    # production main.py entry point so logs from the fake hardware
    # constructors also land in the configured handler.
    logging_setup.configure_console_logging()

    # state_machine loads saved_parameters.json from cwd. Run relative to
    # python/ so dev picks up the same files that get scp'd off the bot.
    # Inside main() so importing this module doesn't have a process-wide
    # side effect.
    os.chdir(PYTHON_DIR)
    # One drivetrain shared by the IMU and GPS fakes, so the harness is a
    # closed loop: commanded wheel speeds move the robot on the map and turn
    # its heading, and the backup/waggle/creep sequence runs to completion.
    vesc = FakeVESCController()
    sm = StateMachine(
        sensors=FakeSensors(vesc=vesc),
        vacuum=FakeVacuum(),
        gps=FakeGPS(vesc=vesc),
        vesc_controller=vesc,
        audio_monitor=FakeAudioMonitor(),
    )
    sm.run()


if __name__ == "__main__":
    main()
