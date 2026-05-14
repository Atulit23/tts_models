git push -u origin main#!/usr/bin/env bash
# Launch the emotional TTS eval dashboard (Streamlit).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${VENV:-$ROOT/../.venv}"
PY="$VENV/bin/python"
STREAMLIT="$VENV/bin/streamlit"

if [[ ! -x "$STREAMLIT" ]]; then
  echo "Installing dashboard deps..."
  "$PY" -m pip install -q -r "$ROOT/requirements-dashboard.txt"
fi

exec "$STREAMLIT" run "$ROOT/app/dashboard.py" \
  --server.address "${HOST:-127.0.0.1}" \
  --server.port "${PORT:-8501}" \
  "$@"
