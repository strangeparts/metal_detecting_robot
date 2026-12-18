# Drive VESC config

Both drive controllers are VESC 6 hardware (hw "60"), firmware 6.05, FOC with hall sensors, 15 pole pairs (ERPM = wheel rpm x 15). The right one is on the MCU's UART; the left is CAN id 55 behind it. The pack is 10S (two 18 V packs in series, 42 V full).

## Current tune (2026-12-02)

Set on both controllers with `vesc_tool.py apply`, stored in their flash:

| Field | Was | Now | Why |
|---|---|---|---|
| `l_current_min` | 0 A | -20 A | 0 meant the speed loop could never brake, so it overshot and coasted |
| `foc_hall_interp_erpm` | 1500 | 150 | below this ERPM the hall angle is used in raw 60-degree steps; 1500 covered the whole driving range (cruise is ~400) |
| `s_pid_kp` | 0.05 | 0.04 | |
| `s_pid_ki` | 0.05 | 0.15 | |
| `s_pid_kd` | 0 | 0 | |
| `sp_pid_loop_rate` | 2 (100 Hz) | 2 | 1 kHz measured no better |

The old gains, with braking disabled, ran a 430 ERPM setpoint at -2500..+4500 ERPM with constant reversals: that was the noise long blamed on cogging. Gains were tuned on the ground, not on blocks: unloaded, anything above ~0.01 oscillates, but loaded on the floor a low-kp, integral-heavy loop stick-slips at turn speeds (the rate surged 3-50 deg/s under a constant command). kp 0.06 and up is audibly noisier.

The Python side was retuned to match (`python/state_machine.py` rotation defaults, and the wheel-speed constants in `python/vesc.py`). The bot's own `saved_parameters.json` carries the same values.

## Tools

- `vesc_tool.py` - `read`, `apply '<json of FIELDS>'`, `measure <erpm> <seconds> <settle>`. See its docstring.
- `run_on_bot.sh <args>` - runs it on the bot in the app image. `BOT=user@host` overrides the target.
- `backup-2026-12-01.json` - both controllers' raw `COMM_GET_MCCONF` / `COMM_GET_APPCONF` replies before any change, hex with the command byte. `apply` refuses to touch a controller whose config differs from this outside the tunable fields and the offsets the firmware recalibrates at boot.

The sketch's `vesc_stage` / `vesc_txn` Bridge methods are what make this possible: Arduino_RPClite rejects requests over 256 bytes, so a ~480-byte `COMM_SET_MCCONF` frame goes over as several `vesc_stage` pieces and one `vesc_txn`.

Example:

```sh
tools/vesc/run_on_bot.sh read
tools/vesc/run_on_bot.sh apply '{"s_pid_kp": 0.04, "s_pid_ki": 0.15}'
```
