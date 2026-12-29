@echo off
chcp 65001 >nul
title Установка — Расшифровка занятий
cd /d "%~dp0"

echo ==============================================================
echo   Установка «Расшифровка занятий»
echo   Всё нужно сделать один раз. Понадобится интернет.
echo ==============================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ОШИБКА] Python не найден.
    echo Установите Python 3.12 с https://www.python.org/downloads/
    echo При установке отметьте галочку "Add python.exe to PATH".
    echo.
    pause
    exit /b 1
)

echo [1/3] Создаю окружение и ставлю библиотеки программы...
python -m venv venv || (echo Не удалось создать окружение. & pause & exit /b 1)
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements.txt || (
    echo Не удалось установить библиотеки. Проверьте интернет и запустите установку ещё раз.
    pause
    exit /b 1
)

echo.
echo [2/3] Локальный ИИ для конспектов и отчётов (Ollama)...
where ollama >nul 2>&1
if errorlevel 1 (
    where winget >nul 2>&1
    if errorlevel 1 (
        echo Установите Ollama вручную: https://ollama.com/download
        echo После установки запустите этот файл ещё раз.
    ) else (
        winget install -e --id Ollama.Ollama --accept-package-agreements --accept-source-agreements
        echo Ollama установлена. Закройте это окно и запустите install_windows.bat ещё раз,
        echo чтобы система увидела новую программу.
        pause
        exit /b 0
    )
)

echo.
echo [3/3] Загружаю языковую модель (около 4.7 ГБ, один раз)...
ollama pull qwen2.5:7b || (
    echo Не удалось загрузить модель. Проверьте интернет и запустите установку ещё раз.
    echo Без модели программа создаст только черновики по шаблону.
    pause
)

echo.
echo ==============================================================
echo   Готово! Запускайте программу через run_windows.bat
echo ==============================================================
pause
exit /b 0
