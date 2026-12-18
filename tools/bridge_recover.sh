#!/bin/bash
# Un-stick a dead Bridge without a power cycle. Run ON THE BOT.
#
# Symptom: every Bridge.call times out (the app logs
# "Request 'setRPM' timed out after 10s"), a container restart does not help.
# Cause: arduino-router's decoder is stuck part-way through a message the MCU
# was sending when it was reset, and the MCU is waiting for a reply.
# Fix: reopen the router's serial port (fresh decoder), then reset the MCU so
# it handshakes and registers its methods again.
#
# The sketch (bridge_preflight) and the app (bridge_health.py) normally heal
# this by themselves; this is the manual version.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "before:  $("$HERE/bridge_call.sh" get_heading 3)"
"$HERE/bridge_call.sh" '$/serial/close' 5 /dev/ttyHS1 > /dev/null
"$HERE/bridge_call.sh" '$/serial/open' 5 /dev/ttyHS1 > /dev/null
"$HERE/mcu_reset.sh" > /dev/null
sleep 8
echo "after:   $("$HERE/bridge_call.sh" get_heading 3)"
