#!/bin/bash
# Usage: tools/vesc/run_on_bot.sh <vesc_tool.py args...>
#
# Copies vesc_tool.py and its config backup to the bot and runs it in the app
# image (the app's Python has arduino.app_utils.Bridge), sharing the router
# socket. Works whether the app container is running or stopped. Needs the
# sketch's vesc_stage / vesc_txn methods, i.e. this branch's sketch flashed.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BOT="${BOT:-arduino@192.168.0.154}"
ssh -o ConnectTimeout=8 "$BOT" 'mkdir -p /tmp/vesc'
scp -q -o ConnectTimeout=8 "$HERE/vesc_tool.py" "$HERE/backup-2026-12-01.json" "$BOT:/tmp/vesc/"
args=$(printf "%q " "$@")
# pipefail on the remote side too, so the exit status is the tool's, not grep's.
ssh -o ConnectTimeout=8 "$BOT" "set -o pipefail; APP=~/ArduinoApps/metaldetectingbot; \
  IMG=\$(docker inspect metaldetectingbot-main-1 --format '{{.Config.Image}}'); \
  GID=\$(getent group arduino-router | cut -d: -f3); \
  docker run --rm --network none --user \"\$(id -u):\$(id -g)\" --group-add \"\$GID\" \
    --entrypoint \"\$APP/.cache/.venv/bin/python\" \
    -v /var/run/arduino-router.sock:/var/run/arduino-router.sock \
    -v \"\$APP:\$APP:ro\" -v /tmp/vesc:/tmp/vesc:ro \
    \"\$IMG\" /tmp/vesc/vesc_tool.py $args 2>&1 | grep -v read_loop"
