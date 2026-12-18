# Metal Detecting Bot

Strange Parts metal-detecting robot built on the Arduino Uno Q. Drives a lawnmower path with the metal detector enabled, backs up + waggles + creeps when it hears a hit, and tries to vacuum up whatever the detector found.

## Deploying to the real bot

The bot is reachable over the local network. Code is deployed by `git pull` on the bot itself, then bouncing the app via `arduino-app-cli`.

- **Host:** `192.168.0.154`
- **Repo path on bot:** `~/ArduinoApps/metaldetectingbot` (clone of this repo)
- **App identifier:** `user:metaldetectingbot` (it comes from the clone directory name, not the GitHub repo `strangeparts/metal_detecting_robot`)
- **Web UI port:** 7000 → http://192.168.0.154:7000/

Typical deploy loop, run on the bot over SSH:

```sh
cd ~/ArduinoApps/metaldetectingbot
git pull
arduino-app-cli app stop user:metaldetectingbot
arduino-app-cli app start user:metaldetectingbot
```

`arduino-app-cli app start ...` alone will also (re)launch a stopped app.

What to know about the running app:

- `arduino-app-cli app start` recompiles and reflashes the sketch, so merging a sketch change is a deploy on the next restart.
- The app runs in docker (container `metaldetectingbot-main-1`). `docker logs` on the bot can fail with `invalid character '\x00'`, so read logs through the web UI's `receive_logs` socket event instead.
- Tuning values in `saved_parameters.json` on the bot override the code defaults (`config_parameters.update(...)` at startup), so a changed default does not reach the bot. New keys do.
- The sketch is built against `arduino:zephyr` 1.1.0 on the bot. Leave the platform in `sketch/sketch.yaml` unversioned: pinning it makes arduino-app-cli build in a sealed profile without Arduino_RouterBridge, and the build fails ([#89](https://github.com/strangeparts/metal-detecting-bot-private/pull/89), closed).

## Running the dev harness on a laptop

`python/dev/run_web_server.py` runs the real `StateMachine` against fake hardware so the web UI / controller / persistence flow can be exercised without the bot.

```sh
cd python/dev
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt  # first time only
source .venv/bin/activate
python run_web_server.py            # serves on :7000
PORT=7001 python run_web_server.py  # macOS AirPlay squats on 7000; use a different port
```

The harness `chdir`s to `python/`, so it reads and writes `python/saved_parameters.json`. The unit suite runs with `cd python && ./run_tests.sh` (see README).

## Logging

All runtime modules log via stdlib `logging`. `python/logging_setup.py` configures two handlers on the root logger:

- A stdout `StreamHandler` whose level comes from the `LOG_LEVEL` env var (default `INFO`). The root logger itself is pinned to `DEBUG` so each handler filters independently.
- A `WebSocketLogHandler` that pushes formatted records to every connected web UI tab as `receive_logs` events. It starts at `LOG_LEVEL` too; its level is mutable at runtime via the log-level buttons in the UI (DEBUG / INFO / WARNING / ERROR), independent of the stdout level.

Per-tick chatter (navigation calculations, the `timer()` context manager, periodic VESC PID logs) is `DEBUG`-level - off by default, available on demand without restarting the bot.

`socketio` / `engineio` / `werkzeug` / `urllib3` / `asyncio` are pinned to `WARNING` regardless of root level so that turning on DEBUG doesn't drag in a third-party firehose. The websocket handler also has a thread-local re-entrancy guard so that any log record emitted *during* a websocket send (by socketio internals etc.) does not infinitely re-enter the handler.

Modules use a standard pattern:

```python
import logging
logger = logging.getLogger(__name__)
```
