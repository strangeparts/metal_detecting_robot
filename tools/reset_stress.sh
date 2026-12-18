#!/bin/bash
# Regression test for the restart hang. Run ON THE BOT, robot stationary.
#
#   tools/reset_stress.sh 12          # 12 quick resets
#   tools/reset_stress.sh 12 6000     # each one held halted 6 s, like a flash
#
# Resets the MCU N times and checks that the Bridge and the IMU come back
# each time. Start the app first (so the Bridge is busy): a reset in the
# middle of a 1.5KB get_gnss_info reply is what used to wedge the router
# every time, and resets in general are what left the BNO085 stuck.
#
# Healthy output: every line "OK" with do_imu and do_gps true.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
n="${1:-12}"; halt_ms="${2:-0}"; bridge_fail=0; imu_fail=0; gps_fail=0
for i in $(seq 1 "$n"); do
  "$HERE/mcu_reset.sh" "$halt_ms" > /dev/null
  sleep 15
  r="$("$HERE/bridge_call.sh" get_gnss_info 4)"
  case "$r" in
    OK*)
      s="OK $(echo "$r" | grep -o '"\(bridge_preflight_rounds\|i2c2_recovery_clocks\|boot_probe_rc\|boot_begin_attempts\|gnss_begin_attempts\|do_imu\|do_gps\)":[^,]*' | tr -d '"' | tr '\n' ' ')"
      case "$r" in *'"do_imu":true'*) ;; *) imu_fail=$((imu_fail + 1));; esac
      case "$r" in *'"do_gps":true'*) ;; *) gps_fail=$((gps_fail + 1));; esac ;;
    *) s="$r"; bridge_fail=$((bridge_fail + 1)) ;;
  esac
  echo "reset $i: $s"
done
echo "bridge failures: $bridge_fail / $n, boots without IMU: $imu_fail / $n, boots without GPS: $gps_fail / $n"
[ "$bridge_fail" -eq 0 ] && [ "$imu_fail" -eq 0 ] && [ "$gps_fail" -eq 0 ]
