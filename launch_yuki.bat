@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
.venv\Scripts\python.exe bootstrap.py || goto fail
.venv\Scripts\python.exe app.py --open %* || goto fail
exit /b 0
:fail
pause
exit /b 1
