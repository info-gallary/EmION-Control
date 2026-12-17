#!/usr/bin/env bash
# EmION Ground Station launcher (Linux / macOS). Windows: EmION_GS.bat
set -e
cd "$(dirname "$0")"
PY=.venv-gs/bin/python
if [ ! -x "$PY" ]; then
  echo "[1/2] creating .venv-gs ..."
  if command -v uv >/dev/null 2>&1; then uv venv .venv-gs; else python3 -m venv .venv-gs; fi
fi
if ! "$PY" -c "import fastapi, uvicorn, paramiko, onnxruntime, numpy, sgp4" 2>/dev/null; then
  echo "[2/2] installing requirements ..."
  if command -v uv >/dev/null 2>&1; then uv pip install --python "$PY" -r requirements.txt
  else "$PY" -m pip install -q -r requirements.txt; fi
fi
# address the Pis use to reach this GS (auto-detected when unset)
exec "$PY" -m control_center ${EMION_GS_HOST:+--advertise-host "$EMION_GS_HOST"} "$@"
