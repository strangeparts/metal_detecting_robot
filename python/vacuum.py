from arduino.app_utils import Bridge
import logging

logger = logging.getLogger(__name__)


class Vacuum:
  ''' 
  A class for controlling the vacuum using a relay shield

  API:
    >>> def turn_on_vacuum():
    >>> def turn_off_vacuum():
  '''

  def __init__(
    self,
    vacuum_relay_pin: int = 1,
  ):
    self.vacuum_relay_pin = vacuum_relay_pin
    self.vacuum_on = False

  def turn_on_vacuum(self):
    """Turn on the vacuum system"""
    if not self.vacuum_on:
      logger.info("Turning on vacuum")
      # Turn on vacuum relay
      Bridge.call("set_relay_state", self.vacuum_relay_pin, True)
      self.vacuum_on = True

  def turn_off_vacuum(self, force=False):
    """Turn off the vacuum system.

    force=True drives the relay low even when this object believes the
    vacuum is already off. The relay is a latched digital output with no
    dead-man (the sketch's set_relay_state is a bare digitalWrite, and
    setup() never drives it low), so a process that died with it
    energized leaves it running. The replacement process constructs
    Vacuum() with vacuum_on=False, which makes every ordinary
    turn_off_vacuum() a no-op - including the one behind the UI's STOPPED
    button - so without a forced call the vacuum runs until the robot
    happens to finish another search sequence, or someone power-cycles it.
    """
    if self.vacuum_on or force:
      logger.info("Turning off vacuum%s", " (forced)" if force and not self.vacuum_on else "")
      # Turn off vacuum relay
      Bridge.call("set_relay_state", self.vacuum_relay_pin, False)
      self.vacuum_on = False