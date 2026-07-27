@echo off
REM EmION-RPi Swarm Control Center launcher (Windows) ? prefers uv, falls back to pip
cd /d "%~dp0"
where uv >nul 2>&1
if %errorlevel%==0 (
  uv run emion-swarm %*
) else (
  echo uv not found - using pip fallback ^(install uv: https://docs.astral.sh/uv/^)
  python -m pip show fastapi >nul 2>&1 || python -m pip install -r requirements.txt
  python -m control_center %*
)
