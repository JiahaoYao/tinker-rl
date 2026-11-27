#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8765}"
HOST="${HOST:-0.0.0.0}"

if [[ -f /home/jimmy/.secrets ]]; then
  set -a
  # shellcheck disable=SC1091
  source /home/jimmy/.secrets
  set +a
fi

if [[ -x /home/jimmy/anaconda3/envs/dl/bin/python3 ]]; then
  PYTHON_BIN="/home/jimmy/anaconda3/envs/dl/bin/python3"
else
  PYTHON_BIN="$(command -v python3)"
fi

exec "$PYTHON_BIN" "$ROOT_DIR/src/dashboard_server.py" \
  --host "$HOST" \
  --port "$PORT" \
  --root "$ROOT_DIR" \
  "$@"
