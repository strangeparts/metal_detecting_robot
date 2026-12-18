"""Hardware and service configuration for the metal-detecting bot."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# NTRIP caster credentials for RTK corrections live in an untracked file at
# the repo root, not in git: EarthScope licenses expire (a noncommercial one
# after a year) and each renewal mints a new username/password, and the old
# pair used to be committed here in plaintext. On the bot that is
# ~/ArduinoApps/metaldetectingbot/ntrip_credentials.json, containing
#   {"user": "...", "password": "..."}
# Get a pair from https://www.earthscope.org/user/licenses.
NTRIP_CREDENTIALS_FILE = Path(__file__).resolve().parent.parent / "ntrip_credentials.json"


def load_ntrip_credentials(path=NTRIP_CREDENTIALS_FILE):
  """Return (user, password) for the NTRIP caster.

  A missing or malformed file returns ("", "") and logs an error rather
  than raising: without corrections the robot still boots, drives manually
  and reports its standalone fix, and the RTCM client's own 401 errors keep
  the problem visible in the log.
  """
  try:
    with open(path) as f:
      data = json.load(f)
    user, password = data["user"], data["password"]
    if not isinstance(user, str) or not isinstance(password, str) or not user or not password:
      raise ValueError("user and password must be non-empty strings")
    return user, password
  except FileNotFoundError:
    logger.error("No NTRIP credentials file at %s - RTK corrections are off. "
                 "Create it with {\"user\": ..., \"password\": ...}.", path)
  except (OSError, ValueError, KeyError, TypeError) as e:
    # json.JSONDecodeError is a ValueError.
    logger.error("Unreadable NTRIP credentials file %s (%s) - RTK corrections are off.", path, e)
  return "", ""
