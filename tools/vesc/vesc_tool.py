"""Read and tune the drive VESCs' motor config over the sketch's raw pass-through.

Runs on the bot inside the app image (see run_on_bot.sh), talking to the MCU's
vesc_stage / vesc_txn Bridge methods, which forward framed VESC packets on the
UART (right controller) and via COMM_FORWARD_CAN to CAN id 55 (left).

  vesc_tool.py read                     # dump both mcconfs (hex) + compare to backup
  vesc_tool.py apply '<json>'           # set tunable fields on both, verify by re-read
  vesc_tool.py measure <erpm> <s> <settle>   # hold setRPM on both, report tracking

`apply` refuses unless each controller's config matches the backup
(backup-2026-12-01.json, or $VESC_BACKUP) everywhere outside FIELDS and the
boot-calibrated offsets, so it can only ever change the fields listed in FIELDS.
COMM_SET_MCCONF stores to the controller's flash: the change survives power cycles.

`measure` spins the wheels: put the robot on blocks, and stop the app container
first (its STOPPED state releases the motors every tick).
"""
import json
import os
import struct
import sys
import time

from arduino.app_utils import Bridge

COMM_GET_VALUES, COMM_SET_MCCONF, COMM_GET_MCCONF, COMM_FORWARD_CAN = 4, 13, 14, 34
CONTROLLERS = (("right_local", None), ("left_can55", 55))

# foc_offsets_current[0..2] (float32_auto) and foc_offsets_voltage[0..2],
# foc_offsets_voltage_undriven[0..2] (float16): re-measured on every power-up
# because foc_offsets_cal_on_boot is set, so they may differ from the backup.
BOOT_CALIBRATED = set(range(275, 299))

BACKUP_PATH = os.environ.get("VESC_BACKUP", os.path.join(os.path.dirname(os.path.abspath(__file__)), "backup-2026-12-01.json"))
with open(BACKUP_PATH) as f:
  BACKUP = json.load(f)


def crc16(data):
  crc = 0
  for b in data:
    crc ^= b << 8
    for _ in range(8):
      crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
  return crc


def frame(payload):
  n = len(payload)
  head = bytes([2, n]) if n < 256 else bytes([3, n >> 8, n & 0xFF])
  return head + payload + crc16(payload).to_bytes(2, "big") + b"\x03"


def unframe(raw):
  if not raw:
    return None
  n, off = (raw[1], 2) if raw[0] == 2 else (raw[1] << 8 | raw[2], 3)
  payload = raw[off:off + n]
  if len(payload) != n or crc16(payload) != int.from_bytes(raw[off + n:off + n + 2], "big"):
    return None
  return payload


# The MCU rejects RPC requests over 256 bytes, so long frames are staged in
# pieces (vesc_stage) and the last piece goes with vesc_txn.
CHUNK = 96


def call_txn(req, timeout_ms):
  req = req or b""
  if len(req) > CHUNK:
    Bridge.call("vesc_stage", "", timeout=5)
    head, req = req[:-CHUNK], req[-CHUNK:]
    for i in range(0, len(head), CHUNK):
      n = Bridge.call("vesc_stage", head[i:i + CHUNK].hex(), timeout=5)
      if n != min(i + CHUNK, len(head)):
        raise RuntimeError("vesc_stage returned %r at offset %d" % (n, i))
  return unframe(bytes.fromhex(Bridge.call("vesc_txn", req.hex(), timeout_ms, timeout=10) or ""))


def txn(cmd, body=b"", can_id=None, timeout_ms=1500, tries=3):
  payload = bytes([cmd]) + body
  if can_id is not None:
    payload = bytes([COMM_FORWARD_CAN, can_id]) + payload
  for _ in range(tries):
    resp = call_txn(frame(payload), timeout_ms)
    if resp is not None and resp[0] == cmd:
      return resp
  return None


def get_mcconf(can_id):
  resp = txn(COMM_GET_MCCONF, can_id=can_id, timeout_ms=2500)
  return resp[1:] if resp else None


def get_values(can_id):
  resp = txn(COMM_GET_VALUES, can_id=can_id, timeout_ms=500, tries=1)
  if not resp:
    return None
  d = resp[1:]
  i_motor = struct.unpack(">i", d[4:8])[0] / 100
  erpm = struct.unpack(">i", d[22:26])[0]
  v_in = struct.unpack(">h", d[26:28])[0] / 10
  return {"erpm": erpm, "i_motor": i_motor, "v_in": v_in, "fault": d[52]}


def cmd_read():
  out = {}
  for name, can in CONTROLLERS:
    conf = get_mcconf(can)
    out[name] = conf.hex() if conf else None
    print(name, "mcconf", len(conf) if conf else None, "matches backup:",
          conf is not None and conf.hex() == bytes.fromhex(BACKUP[name]["mcconf"])[1:].hex())
  print("JSON " + json.dumps(out))


# Tunable fields: name -> (offset into mcconf data, kind). Offsets from
# confgenerator_serialize_mcconf() in release_6_05.
FIELDS = {
    "l_current_min": (12, "f32"),
    "foc_hall_interp_erpm": (227, "f32"),
    "sp_pid_loop_rate": (318, "u8"),
    "s_pid_kp": (319, "f32"),
    "s_pid_ki": (323, "f32"),
    "s_pid_kd": (327, "f32"),
}


def field_bytes(name):
  off, kind = FIELDS[name]
  return set(range(off, off + (1 if kind == "u8" else 4)))


def field_get(conf, name):
  off, kind = FIELDS[name]
  return conf[off] if kind == "u8" else round(struct.unpack(">f", conf[off:off + 4])[0], 7)


def field_put(buf, name, value):
  off, kind = FIELDS[name]
  if kind == "u8":
    buf[off] = int(value)
  else:
    buf[off:off + 4] = struct.pack(">f", float(value))


def cmd_apply(settings):
  unknown = sorted(set(settings) - set(FIELDS))
  if unknown:
    sys.exit("ABORT: not tunable here: %s" % unknown)
  tunable = set().union(*(field_bytes(f) for f in FIELDS))
  # Check both controllers before writing either, so a mismatch on one
  # never leaves the pair half-retuned.
  current = {}
  for name, can in CONTROLLERS:
    conf = get_mcconf(can)
    if conf is None:
      sys.exit("ABORT %s: no mcconf reply" % name)
    want = bytes.fromhex(BACKUP[name]["mcconf"])[1:]
    if len(conf) != len(want):
      sys.exit("ABORT %s: mcconf is %d bytes, backup %d" % (name, len(conf), len(want)))
    bad = [i for i in range(len(conf)) if conf[i] != want[i] and i not in BOOT_CALIBRATED and i not in tunable]
    if bad:
      sys.exit("ABORT %s: differs from the backup outside the tunable fields at %s" % (name, bad[:20]))
    current[name] = conf
  for name, can in CONTROLLERS:
    conf = current[name]
    new = bytearray(conf)
    for f, v in settings.items():
      field_put(new, f, v)
    new = bytes(new)
    if new != conf:
      ack = txn(COMM_SET_MCCONF, new, can_id=can, timeout_ms=4000, tries=1)
      if ack is None:
        # Flash write can outlast one txn; listen once more before re-reading.
        late = call_txn(b"", 4000)
        ack = late if late is not None and late[0] == COMM_SET_MCCONF else None
      time.sleep(0.5)
    else:
      ack = "unchanged"
    after = get_mcconf(can)
    ok = after == new
    print(name, "ack:", ack is not None, "verified:", ok,
          json.dumps({f: field_get(after or new, f) for f in FIELDS}), flush=True)
    if not ok:
      sys.exit("ABORT %s: re-read does not match what was written" % name)


def cmd_measure(erpm, seconds, settle):
  samples = {name: [] for name, _ in CONTROLLERS}
  try:
    t0 = time.monotonic()
    last_cmd = 0.0
    while time.monotonic() - t0 < seconds:
      now = time.monotonic() - t0
      if now - last_cmd >= 0.1:
        for can in (0, 55):
          Bridge.call("setRPM", float(erpm), can)
        last_cmd = now
      for name, can in CONTROLLERS:
        v = get_values(can)
        if v and time.monotonic() - t0 >= settle:
          samples[name].append((v["erpm"], abs(v["i_motor"])))
  finally:
    for _ in range(3):
      for can in (0, 55):
        Bridge.call("setCurrent", 0.0, can)
      time.sleep(0.05)
  out = {}
  for name, s in samples.items():
    if not s:
      out[name] = None
      continue
    e = [x[0] for x in s]
    i = [x[1] for x in s]
    mean = sum(e) / len(e)
    rms_err = (sum((x - erpm) ** 2 for x in e) / len(e)) ** 0.5
    out[name] = {"n": len(e), "mean_erpm": round(mean), "rms_err": round(rms_err), "min": min(e), "max": max(e),
                 "reversals": sum(1 for x in e if x < 0), "mean_abs_i": round(sum(i) / len(i), 2)}
  print("MEASURE " + json.dumps(out), flush=True)


if __name__ == "__main__":
  mode = sys.argv[1] if len(sys.argv) > 1 else ""
  if mode == "read":
    cmd_read()
  elif mode == "apply" and len(sys.argv) == 3:
    cmd_apply(json.loads(sys.argv[2]))
  elif mode == "measure" and len(sys.argv) == 5:
    cmd_measure(float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]))
  else:
    sys.exit(__doc__)
