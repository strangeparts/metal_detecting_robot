#!/bin/bash
# Reset only the STM32 (not Linux), the same way the flasher does at the end
# of an upload. Run ON THE BOT. Takes ~2 s, versus ~4 min for the reflash
# that `arduino-app-cli app start` does.
#
# The two memory writes are the flasher's own (flash_sketch.cfg in the
# arduino:zephyr core): 0x40036400 is the loader's "app is ready" magic -
# without it the loader waits forever and never starts the sketch - and
# 0xE000EDF0 clears the debug-enable bit OpenOCD leaves set.
#
#   tools/mcu_reset.sh          # reset and run
#   tools/mcu_reset.sh 6000     # hold the MCU halted for 6 s first, like a
#                               # real flash does while it writes the image
set -euo pipefail
HALT_MS="${1:-0}"
/opt/openocd/bin/openocd -d0 -s /opt/openocd -f openocd_gpiod.cfg \
  -c "reset_config srst_only srst_nogate srst_push_pull connect_assert_srst; init; reset halt; sleep $HALT_MS; resume; sleep 100; mww 0x40036400 0xCAFFEEEE; mww 0xE000EDF0 0xA05F0000; shutdown" \
  2>&1 | grep -v '^$' | tail -3
