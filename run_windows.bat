@echo off
rem ASCII-only on purpose: cmd.exe misreads non-ASCII text in .bat files.
title Tutor Transcript
cd /d "%~dp0"

set "PY="
where py >nul 2>&1 && set "PY=py -3"
if not defined PY where python >nul 2>&1 && set "PY=python"
if not defined PY goto nopython

if exist "venv\Scripts\pythonw.exe" goto start

echo First run: creating environment and installing libraries.
echo This needs internet and takes a few minutes.
%PY% -m venv venv
if errorlevel 1 goto fail
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail

:start
start "" venv\Scripts\pythonw.exe main.py
exit /b 0

:nopython
echo [ERROR] Python was not found.
echo Install Python 3.12 from https://www.python.org/downloads/windows/
echo and tick "Add python.exe to PATH" on the first installer screen.
echo Then close this window and run it again.
goto end

:fail
echo [ERROR] Setup failed. Check the internet connection and run again.
goto end

:end
pause
exit /b 1
