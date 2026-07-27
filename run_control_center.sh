#!/usr/bin/env bash
# EmION-RPi Swarm Control Center launcher (Linux / macOS / Jetson) — prefers uv
cd "$(dirname "$0")"
if command -v uv >/dev/null 2>&1; then
  exec uv run emion-swarm "$@"
else
  echo "uv not found - using pip fallback (install uv: https://docs.astral.sh/uv/)"
  python3 -m pip show fastapi >/dev/null 2>&1 || python3 -m pip install -r requirements.txt
  exec python3 -m control_center "$@"
fi
