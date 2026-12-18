from audio_monitor import AudioMonitor
from bridge_health import wait_for_bridge
from config import load_ntrip_credentials
from gps import GPS
from sensors import Sensors
from state_machine import StateMachine
from vacuum import Vacuum
from vesc import VESCController
import logging_setup
import signal
import time


def _exit_on_sigterm(signum, frame):
  # `arduino-app-cli app stop` sends SIGTERM. Python's default disposition
  # kills the interpreter without unwinding, and as PID 1 in a container it
  # ignores the signal outright - either way the `finally` in
  # StateMachine.run() that stops the motors never runs, and the VESCs keep
  # their last setpoint. Raising SystemExit unwinds the control loop instead.
  raise SystemExit(0)


def main():
  signal.signal(signal.SIGTERM, _exit_on_sigterm)
  # Configure stdout logging before constructing anything: hardware
  # constructors (Sensors, GPS, AudioMonitor) and their background threads
  # may emit log records before StateMachine.__init__ even runs.
  logging_setup.configure_console_logging()
  time.sleep(15)
  # The hardware constructors below call the sketch straight away. If the
  # Bridge is not answering (a stuck router after a reflash) this waits and
  # heals it instead of letting the first call take the app down.
  wait_for_bridge()
  rtk_user, rtk_password = load_ntrip_credentials()
  state_machine = StateMachine(
    sensors=Sensors(),
    vacuum=Vacuum(),
    gps=GPS(rtcm_user=rtk_user, rtcm_password=rtk_password),
    vesc_controller=VESCController(),
    audio_monitor=AudioMonitor(),
  )
  state_machine.run()


if __name__ == "__main__":
  main()
