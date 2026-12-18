"""Wait for the Arduino Bridge at startup, and heal a stuck arduino-router.

The Python app reaches the sketch through arduino-router, which keeps
decoder state for the MCU's serial link. If the MCU was reset part-way
through sending a message (a reflash does this), the router can be left
waiting for the rest of it and swallowing everything the rebooted MCU sends,
so every Bridge.call times out. Before 2026-12-01 that meant a power cycle,
and an app that crashed on its first Bridge call.

The sketch defends itself now (bridge_preflight() in sketch.ino pushes enough
bytes through to unstick the decoder). This is the Linux-side half, for the
cases that cannot: the router exposes "$/serial/close" and "$/serial/open",
and reopening the port gives it a fresh decoder. The sketch's preflight is
still retrying at that point, so its next attempt gets an answer.

What this cannot fix: an MCU that had already registered its methods when
the port was reopened. The router forgets a connection's methods when the
connection drops and the sketch only registers them in setup(), so that
needs an MCU reset - which the next `arduino-app-cli app start` does.
"""
import logging
import time

from arduino.app_utils import Bridge

logger = logging.getLogger(__name__)

ROUTER_SERIAL_PORT = "/dev/ttyHS1"
# Served from the sketch's cache: no I2C, no UART, safe to call at any time.
PROBE_METHOD = "get_gnss_info"
PROBE_TIMEOUT_S = 3.0
RETRY_INTERVAL_S = 2.0
# Consecutive timeouts before the router's serial port is reopened. One
# timeout can be an MCU that is still booting; three in a row is a link
# that is not going to answer.
REOPEN_AFTER_TIMEOUTS = 3


def reopen_router_serial(bridge=Bridge):
  """Give arduino-router a fresh decoder on the MCU link. True on success."""
  try:
    bridge.call("$/serial/close", ROUTER_SERIAL_PORT, timeout=5)
    bridge.call("$/serial/open", ROUTER_SERIAL_PORT, timeout=5)
  except Exception:
    logger.exception("Could not reopen the router's serial port")
    return False
  logger.warning("Reopened the router's serial port %s", ROUTER_SERIAL_PORT)
  return True


def wait_for_bridge(bridge=Bridge, sleep=time.sleep, max_attempts=None):
  """Block until the sketch answers over the Bridge.

  Returns the number of attempts it took, or 0 if max_attempts ran out.
  With max_attempts=None (the default) it never gives up: the app can do
  nothing without the MCU, and exiting would only leave the container
  stopped with nobody to restart it.
  """
  attempt = 0
  timeouts_in_a_row = 0
  while max_attempts is None or attempt < max_attempts:
    attempt += 1
    try:
      bridge.call(PROBE_METHOD, timeout=PROBE_TIMEOUT_S)
    except TimeoutError:
      timeouts_in_a_row += 1
      logger.warning("Bridge not answering (attempt %d, %d timeouts in a row)",
                     attempt, timeouts_in_a_row)
      if timeouts_in_a_row >= REOPEN_AFTER_TIMEOUTS:
        reopen_router_serial(bridge)
        timeouts_in_a_row = 0
    except Exception as exc:
      # Typically "method ... not available": the router is fine and the
      # sketch has not registered its methods (yet). Reopening the port
      # would not help and would drop any registration in progress.
      timeouts_in_a_row = 0
      logger.warning("Bridge not ready (attempt %d): %s", attempt, exc)
    else:
      if attempt > 1:
        logger.warning("Bridge answered after %d attempts", attempt)
      return attempt
    sleep(RETRY_INTERVAL_S)
  logger.error("Bridge did not answer in %d attempts", attempt)
  return 0
