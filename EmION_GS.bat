@echo off
setlocal EnableExtensions
title EmION Ground Station (GS)
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
cd /d "%~dp0"

echo.
echo   =====================================================
echo     EmION Ground Station  -  Raspberry Pi satellite-constellation testbed
echo   =====================================================
echo.

rem Hotspot address of this laptop. The Pis report here.
if not defined EMION_GS_HOST set EMION_GS_HOST=192.168.137.1

set "PY=%~dp0.venv-gs\Scripts\python.exe"
if exist "%PY%" goto deps

echo [1/4] First run: creating the Python environment .venv-gs ...
where uv >nul 2>&1
if errorlevel 1 goto mkvenv_py
uv venv "%~dp0.venv-gs"
goto venv_check
:mkvenv_py
where py >nul 2>&1
if errorlevel 1 goto mkvenv_python
py -3 -m venv "%~dp0.venv-gs"
goto venv_check
:mkvenv_python
python -m venv "%~dp0.venv-gs"
:venv_check
if exist "%PY%" goto deps
echo.
echo   ERROR: could not create a Python environment.
echo   Install Python 3.10 or newer from python.org, or uv, then run this file again.
pause
exit /b 1

:deps
echo [2/4] Checking packages ...
"%PY%" -c "import fastapi, uvicorn, paramiko, onnxruntime, numpy, sgp4; import importlib.util as u; assert u.find_spec('python_multipart') or u.find_spec('multipart')" >nul 2>&1
if not errorlevel 1 goto firewall
echo        installing packages - needs internet, about 1-2 minutes the first time ...
where uv >nul 2>&1
if errorlevel 1 goto pip_install
uv pip install --python "%PY%" -r requirements.txt
goto deps_check
:pip_install
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt
:deps_check
"%PY%" -c "import fastapi, uvicorn, paramiko, onnxruntime, numpy, sgp4" >nul 2>&1
if not errorlevel 1 goto firewall
echo.
echo   ERROR: package installation failed - check the internet connection and run again.
pause
exit /b 1

:firewall
echo [3/4] Windows Firewall rule for ports 8000 + 8801-8830 (virtual satellites) ...
netsh advfirewall firewall show rule name=EmION_GS_8000_8830 >nul 2>&1
if not errorlevel 1 goto start
echo        a Windows admin prompt appears once - click Yes so the satellites can reach the GS
powershell -NoProfile -Command "Start-Process netsh -Verb RunAs -Wait -ArgumentList 'advfirewall firewall add rule name=EmION_GS_8000_8830 dir=in action=allow protocol=TCP localport=8000,8801-8830 profile=any'"

:start
echo [4/4] Starting the Ground Station ...
echo.
echo     Mission Control opens in your browser:  http://127.0.0.1:8000/
echo     Satellites report to http://%EMION_GS_HOST%:8000  - keep the Mobile Hotspot ON
echo     The GUI opens on this laptop only. Close this window to stop the GS.
echo.
"%PY%" -m control_center --advertise-host %EMION_GS_HOST%
echo.
echo Ground Station stopped.
pause
