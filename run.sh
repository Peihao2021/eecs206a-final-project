#!/usr/bin/env bash
# ---------------------------------------------------------------------------------------------
# Domino Builder - one command to run everything.
#
#   ./run.sh                 start the web UI (http://localhost:8000) - simulation works anywhere,
#                            the "Real robot" tab works when ROS 2 is sourced in this terminal
#   ./run.sh --selftest      30 s headless check: environment + one full simulated build
#   PORT=8080 ./run.sh       another port          ./run.sh --host 0.0.0.0   reachable from the LAN
#
# The first run creates ./.venv and installs the Python packages (about one minute).
# ---------------------------------------------------------------------------------------------
set -e
cd "$(dirname "$0")"
PORT="${PORT:-8000}"

have() { command -v "$1" >/dev/null 2>&1; }

if [ ! -x .venv/bin/python ]; then
  echo "[setup] creating the Python environment in .venv (first run only)..."
  if have uv; then
    uv venv --python 3.10 .venv 2>/dev/null || uv venv .venv
  elif python3 -m venv .venv 2>/dev/null && [ -x .venv/bin/pip ]; then
    :
  else
    rm -rf .venv
    echo "[setup] python3-venv is not available here - fetching 'uv' (a single static binary) into ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    uv venv --python 3.10 .venv 2>/dev/null || uv venv .venv
  fi
fi

if [ ! -f .venv/.deps_ok ] || [ requirements.txt -nt .venv/.deps_ok ]; then
  echo "[setup] installing Python packages..."
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  if have uv; then
    uv pip install --python .venv/bin/python -r requirements.txt
  else
    .venv/bin/python -m pip install -q --upgrade pip
    .venv/bin/python -m pip install -q -r requirements.txt
  fi
  touch .venv/.deps_ok
fi

# optional local secrets (never committed): OPENAI_API_KEY=... for the "Agent design" button
if [ -f .env ]; then set -a; . ./.env; set +a; fi

# the app itself needs no ROS; keep ROS' Python path out of the virtualenv (the bridge re-sources ROS)
unset PYTHONPATH

if [ "$1" = "--selftest" ]; then
  shift
  exec .venv/bin/python scripts/selftest.py "$@"
fi
exec .venv/bin/python -m domino.server --port "$PORT" "$@"
