@echo off
rem ASCII-only on purpose: cmd.exe misreads non-ASCII text in .bat files.
title Tutor Transcript - setup
cd /d "%~dp0"

echo ==============================================================
echo   Tutor Transcript - one-time setup (internet required)
echo ==============================================================
echo.

set "PY="
where py >nul 2>&1 && set "PY=py -3"
if not defined PY where python >nul 2>&1 && set "PY=python"
if not defined PY (
    echo [ERROR] Python was not found.
    echo Install Python 3.12 from https://www.python.org/downloads/windows/
    echo and tick "Add python.exe to PATH". Then run this file again.
    pause
    exit /b 1
)

echo [1/3] Creating environment and installing libraries...
%PY% -m venv venv
if errorlevel 1 (echo [ERROR] Could not create venv. & pause & exit /b 1)
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (echo [ERROR] Could not install libraries. Check internet and run again. & pause & exit /b 1)

echo.
echo [2/3] Local AI for notes and reports (Ollama)...
where ollama >nul 2>&1
if not errorlevel 1 goto model

where winget >nul 2>&1
if errorlevel 1 (
    echo Install Ollama manually from https://ollama.com/download
    echo then run this file again.
    goto done
)
winget install -e --id Ollama.Ollama --accept-package-agreements --accept-source-agreements
echo Ollama installed. Close this window and run install_windows.bat again
echo so Windows can see it.
pause
exit /b 0

:model
echo.
echo [3/3] Downloading the language model (about 4.7 GB, once)...
ollama pull qwen2.5:7b
if errorlevel 1 (
    echo [ERROR] Model download failed. Check internet and run again.
    echo Without the model the app creates template drafts only.
)

:done
echo.
echo ==============================================================
echo   Done. Start the program with run_windows.bat
echo ==============================================================
pause
exit /b 0
