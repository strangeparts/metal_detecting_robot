#!/bin/bash
# Test runner for the Metal Detecting Bot suite - the same steps CI runs
# (.github/workflows/python-tests.yml), minus the smoke sequence.
#
# Prefers python/dev/.venv, the one interpreter in the repo with the
# third-party deps (numpy, pymap3d, flask, pytest, coverage) installed:
#
#   python3 -m venv dev/.venv && dev/.venv/bin/pip install -r dev/requirements.txt
#
# Falls back to whatever python3 is on PATH.

cd "$(dirname "$0")" || exit 1

if [ -x dev/.venv/bin/python ]; then
  PYTHON=dev/.venv/bin/python
else
  PYTHON=python3
fi

echo "Metal Detecting Bot - Test Suite Runner"
echo "=================================================="
echo "python: $PYTHON"

# audio_monitor_test.py is written pytest-style (plain classes, no
# unittest.TestCase), so unittest discovery imports it for zero tests. pytest
# collects both styles; fall back to unittest discovery without it.
if ! "$PYTHON" -c "import pytest" 2>/dev/null; then
  echo "pytest not installed: audio_monitor_test.py will not run"
  exec "$PYTHON" -m unittest discover -p "*_test.py"
fi

# With coverage installed, report it and enforce the .coveragerc floor.
if "$PYTHON" -c "import coverage" 2>/dev/null; then
  "$PYTHON" -m coverage run -m pytest -q -p no:cacheprovider . || exit 1
  exec "$PYTHON" -m coverage report
fi

exec "$PYTHON" -m pytest -q -p no:cacheprovider .
