@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" goto installed
py -3.12 --version >nul 2>&1
if not errorlevel 1 (
    py -3.12 -m venv .venv
) else (
    python -m venv .venv
)
if errorlevel 1 goto fail
:installed
set "P=.venv\Scripts\python.exe"
if exist ".venv\configured" goto ready
"%P%" -m pip install -r requirements.txt
if errorlevel 1 goto fail
"%P%" -B src\check.py
if errorlevel 1 goto fail
echo OK > ".venv\configured"
:ready
dir /b /s "data\raw\001_O.png" >nul 2>&1
if errorlevel 1 (
  "%P%" data/download_comofod.py
  echo Extract CoMoFoD small into data/raw then continue.
  pause
)

"%P%" -B src/evaluate.py --quick
if errorlevel 1 goto fail
start "" "demo_output\localisation_examples.png"
pause
exit /b 0
:fail
echo Check Python 3.12, dependencies and data. Read README.md.
pause
exit /b 1
