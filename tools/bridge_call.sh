#!/bin/bash
# Call one Bridge method from the bot's Linux side without the app running.
# Run ON THE BOT.
#
#   tools/bridge_call.sh get_heading
#   tools/bridge_call.sh get_gnss_info 5          # optional timeout, seconds
#   tools/bridge_call.sh '$/serial/close' 5 /dev/ttyHS1
#
# Prints "OK <value>" or "ERR <ExceptionType> <message>". Two failures worth
# telling apart:
#   ERR TimeoutError ...            the router forwarded the call and the MCU
#                                   never answered (stuck link - see
#                                   bridge_recover.sh)
#   ERR ... not available ...       the sketch has not registered its methods
#                                   (not running yet, or the router dropped
#                                   the connection)
#
# It runs in the app's own image because the `arduino` user is not in the
# arduino-router group that owns the socket; the container is given it.
set -euo pipefail
APP_DIR="${APP_DIR:-$HOME/ArduinoApps/metaldetectingbot}"
IMAGE="$(docker inspect metaldetectingbot-main-1 --format '{{.Config.Image}}')"
ROUTER_GID="$(getent group arduino-router | cut -d: -f3)"
method="$1"; timeout="${2:-3}"; shift; shift || true
docker run --rm --network none --user "$(id -u):$(id -g)" --group-add "$ROUTER_GID" \
  --entrypoint "$APP_DIR/.cache/.venv/bin/python" \
  -v /var/run/arduino-router.sock:/var/run/arduino-router.sock \
  -v "$APP_DIR:$APP_DIR:ro" \
  "$IMAGE" -c '
import sys
from arduino.app_utils import Bridge
try:
    print("OK", Bridge.call(sys.argv[1], *sys.argv[3:], timeout=float(sys.argv[2])))
except Exception as exc:
    print("ERR", type(exc).__name__, exc)
' "$method" "$timeout" "$@" 2>&1 | grep -E '^(OK|ERR)' | tail -1
