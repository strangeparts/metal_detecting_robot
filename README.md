# Strangeparts Metal Detecting Robot
## Overview
Using the Arduino UNO Q, we've created a robot that will make you rich in mere decades! It follows a lawnmower-style search pattern using RTK GPS for centimeter-level positioning, listens to a Minelab metal detector, and tells coins from junk iron by the pitch of its tone. When it hears a coin it backs up, searches the spot, and tries to vacuum it up. You can watch and drive it from a web page served by the UNO Q.

## Usage
When using this repo as an app for your Arduino Uno Q, clone it into the _"ArduinoApps/"_ apps directory as `metaldetectingbot`. The app id comes from the directory name, so it is `user:metaldetectingbot`:

```sh
git clone https://github.com/strangeparts/metal_detecting_robot.git ~/ArduinoApps/metaldetectingbot
```

To launch the app either start it in App Lab or run the following command,

```arduino-app-cli app start user:metaldetectingbot```

If needed you can stop the app,

```arduino-app-cli app stop user:metaldetectingbot```

or restart it (this is also how to deploy: `git pull` in the app directory first). `app start` recompiles and reflashes the sketch,

```arduino-app-cli app stop user:metaldetectingbot && arduino-app-cli app start user:metaldetectingbot```

## Hardware
The following is the hardware we used to make the Metal Detecting Robot
- 1x Arduino Uno Q 2GB/4GB https://store.arduino.cc/products/uno-q
- 1x BNO085 Inertial Measurement Unit (IMU), wired to **D20/D21 (i2c2)** - NOT the QWIIC connector. A board still wired to QWIIC boots with `do_imu` false and reports a fixed 90.0 heading. https://www.digikey.com/en/products/detail/adafruit-industries-llc/4646/12609996
- 1x SparkFun GPS-RTK-SMA Board - ZED-F9P over QWIIC i2c (i2c4, sole device on that bus), with the GNSS antenna that comes in the kit https://www.digikey.com/en/products/detail/sparkfun-electronics/18292/16639742
- 1x Seeed Studio, Relay Shield V3.0 https://www.digikey.com/en/products/detail/seeed-technology-co-ltd/103030009/5774758
- 1x Dual VESC6.6 Electronic Speed Controller https://www.amazon.com/gp/product/B0B5KBQG19
- 2x Motors from a hoverboard (one hoverboard) https://www.walmart.com/ip/Razor-15156287-LED-Lights-UL2272-Certified-Self-Balancing-Hoverboard-Scooter-Black/370416881
- 1x Minelab Vanquish 340 Metal Detector https://www.basspro.com/p/minelab-vanquish-340-metal-detector?searchTerm=vanquish%20340
- 1x Plugable USB Audio Adapter, carries the metal detector's audio into the UNO Q https://plugable.com/products/usb-audio
- 1x Ryobi 18v Vacuum Cleaner https://www.homedepot.com/p/RYOBI-ONE-18V-Cordless-1-Gal-Wet-Dry-Vacuum-Tool-Only-PCL733B/320032946
- 2x Ryobi ONE+ 18v batteries (we used aftermarket 6000mAh RB18L50-compatible packs), wired in series so the motors run at 36v
- 2x Ryobi 18v battery adapters ("Power Wheel" conversion kits with fuse and 12AWG leads) to wire the batteries in
- 1x 36v Buck converter for USB power https://www.amazon.com/gp/product/B01NALDSJ0/ref=ox_sc_act_title_1

## Wiring Diagram

```mermaid
flowchart LR
  subgraph POWER["Power"]
    BATT["2x Ryobi 18V batteries<br/>in series = 36V<br/>(via Power Wheel adapters)"]
    ESTOP["E-STOP button"]
    BUCK["36V to 5V<br/>buck converter"]
    HUB["USB-C hub"]
  end
  subgraph UNOQ["Arduino UNO Q"]
    LINUX["Linux SoC<br/>(Python app, web UI)"]
    MCU["STM32 MCU<br/>(sketch)"]
    LINUX <-->|"RPC Bridge"| MCU
  end
  subgraph SENSORS["Sensors"]
    DET["Minelab Vanquish 340<br/>metal detector"]
    AUDIO["Plugable USB<br/>audio adapter"]
    GPS["SparkFun ZED-F9P<br/>RTK GPS + antenna"]
    IMU["BNO085 IMU"]
  end
  subgraph DRIVE["Motors"]
    ESCR["VESC (right)"]
    ESCL["VESC (left)"]
    MR["Right hub motor"]
    ML["Left hub motor"]
    RELAY["Relay shield"]
    VAC["Ryobi 18V vacuum<br/>(own battery)"]
  end
  BATT -->|36V| ESTOP -->|36V| ESCR
  BATT -->|36V| BUCK -->|5V| HUB -->|USB-C| LINUX
  DET -->|"3.5mm audio"| AUDIO -->|USB| HUB
  GPS -->|"QWIIC (i2c4)"| MCU
  IMU -->|"D20/D21 (i2c2)"| MCU
  MCU -->|"UART, pins 0/1"| ESCR
  ESCR -->|"CAN, id 55"| ESCL
  ESCR --> MR
  ESCL --> ML
  MCU -->|"pins 4-7"| RELAY -->|"switches"| VAC
```

## Development notes

### RTK corrections

The bot pulls RTK corrections from the EarthScope NTRIP caster. Its login is
not in git: put it in `ntrip_credentials.json` at the repo root on the bot
(`~/ArduinoApps/metaldetectingbot/ntrip_credentials.json`, gitignored):

```json
{"user": "...", "password": "..."}
```

Credentials come from https://www.earthscope.org/user/licenses. Licenses
expire (noncommercial after a year), and a renewal mints a new pair. When the
log shows `NTRIP handshake failed: HTTP/1.1 401 Unauthorized` every 5 s, the
license has lapsed: renew it, update the file, and restart the app.

### Tests

The Python control code has a unit suite that runs on a laptop against the
fake hardware in `python/dev/` (no bot needed) and enforces a coverage floor:

```sh
cd python
python3 -m venv dev/.venv && dev/.venv/bin/pip install -r dev/requirements.txt
./run_tests.sh
```

CI (`.github/workflows/python-tests.yml`) runs the same suite plus a lint
pass and the real-clock `dev/smoke_sequence.py` on every PR. The suite
never sleeps: drivers, watchdogs and the RTCM client take an injected clock.
The Arduino sketch in `sketch/` has no automated tests; changes there still
need a bench test on the bot.

### Restarting the bot, and what to do when the Bridge is dead

`arduino-app-cli app start` reflashes the sketch, which resets the MCU but
not Linux, the router, or the sensors. Four things used to go wrong after
that and needed a power cycle or another restart; all four now heal by
themselves:

| Symptom | Cause | What heals it |
|---|---|---|
| Every `Bridge.call` times out (`Request 'setRPM' timed out after 10s`) | The MCU was reset part-way through a message, so `arduino-router` is still waiting for the rest and swallows the rebooted MCU's handshake | `bridge_preflight()` in the sketch pushes enough bytes through to unstick the router before `Bridge.begin()`; `python/bridge_health.py` reopens the router's serial port if that is not enough |
| App container exits at startup | The first motor command hit that dead Bridge | `wait_for_bridge()` in `main.py` waits for the sketch instead |
| No heading (`do_imu` false, `boot_probe_rc` -5) | The BNO085 was cut off mid-byte and holds the I2C bus | `i2c2_bus_recovery()` clocks it out; the IMU handshake retries |
| No GPS (`do_gps` false) | After some restarts the receiver does not answer its startup poll for about 20 s (probably stuck on a half-received frame; not proven) | After a failed attempt the sketch sends filler bytes and tries again; `loop()` keeps retrying `gnss.begin()` every 5 s until it answers |

`get_gnss_info` reports what the last boot needed: `bridge_preflight_rounds`
(1 = the router answered straight away), `i2c2_recovery_clocks` (negative =
the IMU really was holding the bus), `boot_begin_attempts` (IMU),
`gnss_begin_attempts` and `gnss_begin_log` (one entry per GPS attempt: the
I2C result, bytes waiting, how long it took, whether it worked).

If it still happens, there are tools for the bot's shell in `tools/`, none of
which need a power cycle:

```sh
tools/bridge_call.sh get_heading   # one Bridge call, without the app
tools/bridge_recover.sh            # reopen the router's serial port + reset the MCU
tools/mcu_reset.sh                 # MCU-only reset, ~2 s instead of a ~1 min reflash
tools/reset_stress.sh 12           # regression test: N resets, Bridge and IMU must survive
```

Run `reset_stress.sh` with the app running after any change to the sketch's
`setup()` - a reset in the middle of Bridge traffic is the case that matters.

## License

Our code is MIT licensed - see [LICENSE](LICENSE). The VESC protocol files in `sketch/` (`buffer.*`, `crc.*`, `datatypes.h`) are from Benjamin Vedder's VESC project and are GPL v3.
