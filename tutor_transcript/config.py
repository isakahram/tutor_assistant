"""Пути, константы и журнал работы.

Константы распознавания — здесь; пользовательские настройки (ученик, движок
генерации) лежат в settings.json (см. :mod:`tutor_transcript.settings`).
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from pathlib import Path

APP_NAME = "TutorTranscript"
APP_TITLE = "Расшифровка занятий"
APP_SUBTITLE = "Запись звука занятия → текст"

#: Папка результатов (конспект, отчёт, расшифровка) — рабочий стол.
#: Реальный путь определяется во время работы (см. :func:`desktop_dir`),
#: поэтому программа работает на любом компьютере, в том числе с OneDrive.

#: Модель распознавания. ``base`` — требование скорости; менять не нужно.
MODEL_SIZE = "base"

#: Язык распознавания (передаётся в модель явно).
LANGUAGE = "ru"

#: Частота дискретизации WAV (её же ждёт Whisper — без пересчёта).
SAMPLE_RATE = 16_000

#: Сколько секунд звука модель обрабатывает за один проход (батч).
#: Чанки по 30 с — это максимальный контекст Whisper; 8 штук в батче дают
#: максимальную загрузку всех ядер процессора.
CHUNK_SECONDS = 30
BATCH_SIZE = 8

#: Сколько потоков отдавать CTranslate2 (0 — определить автоматически).
CPU_THREADS = 0

#: Сколько секунд будем ждать закрытия потока при остановке записи.
STOP_TIMEOUT = 5.0

#: Раз в сколько секунд обновлять состояние в журнале/интерфейсе.
UI_TICK_MS = 250

LOG_FILENAME = "app.log"


# --------------------------------------------------------------------------- #
#  Пути
# --------------------------------------------------------------------------- #
def app_data_dir() -> Path:
    """Папка для служебных файлов приложения (журнал, модели, временный WAV)."""
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    path = Path(base) / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_path() -> Path:
    """Файл настроек: ``%APPDATA%\\TutorTranscript\\settings.json``."""
    return app_data_dir() / "settings.json"


def desktop_dir() -> Path:
    """Реальный путь к рабочему столу текущего пользователя (Windows).

    Сначала спрашиваем у Windows (учитывает перенос на OneDrive), затем
    ``%USERPROFILE%\\Desktop``. На других системах — ``~/Desktop``.
    """
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _GUID(ctypes.Structure):
                _fields_ = [("data", ctypes.c_byte * 16)]

            # FOLDERID_Desktop = {B4BFCC3A-DB2C-424C-B029-7FE99A87C641}
            folder_id = _GUID()
            folder_id.data = (ctypes.c_byte * 16)(
                0x3A, 0xCC, 0xBF, 0xB4, 0x2C, 0xDB, 0x4C, 0x42,
                0xB0, 0x29, 0x7F, 0xE9, 0x9A, 0x87, 0xC6, 0x41)
            path_ptr = ctypes.c_wchar_p()
            shell32 = ctypes.windll.shell32  # type: ignore[attr-defined]
            ole32 = ctypes.windll.ole32  # type: ignore[attr-defined]
            result = shell32.SHGetKnownFolderPath(
                ctypes.byref(folder_id), 0, None, ctypes.byref(path_ptr))
            if result == 0 and path_ptr.value:
                path = Path(path_ptr.value)
                ole32.CoTaskMemFree(path_ptr)
                return path
        except Exception:  # noqa: BLE001 - переходим к запасному варианту
            pass
        return Path(os.environ.get("USERPROFILE") or Path.home()) / "Desktop"
    home = Path.home()
    desktop = home / "Desktop"
    if not desktop.is_dir():
        desktop = home / "Рабочий стол"
    return desktop


def output_dir() -> Path:
    """Куда сохранять расшифровку и HTML: рабочий стол.

    Если рабочего стола нет и его нельзя создать — используется домашняя папка.
    """
    desktop = desktop_dir()
    try:
        desktop.mkdir(parents=True, exist_ok=True)
        return desktop
    except OSError:
        fallback = Path.home()
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def temp_dir() -> Path:
    """Папка для временного WAV (удаляется сразу после расшифровки)."""
    path = app_data_dir() / "temp"
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir() -> Path:
    """Папка, куда один раз скачивается модель распознавания."""
    path = app_data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def log_path() -> Path:
    return app_data_dir() / LOG_FILENAME


# --------------------------------------------------------------------------- #
#  Журнал
# --------------------------------------------------------------------------- #
def setup_logging(debug: bool = False) -> logging.Logger:
    """Пишет журнал в файл (``%APPDATA%\\TutorTranscript\\app.log``) и в консоль."""
    root = logging.getLogger()
    if getattr(root, "_tutor_configured", False):
        return root

    root.setLevel(logging.DEBUG if debug else logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"
    )

    try:
        handler = logging.handlers.RotatingFileHandler(
            log_path(), maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        handler.setFormatter(fmt)
        root.addHandler(handler)
    except Exception:  # noqa: BLE001 - журнал не критичен
        pass

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)

    root._tutor_configured = True  # type: ignore[attr-defined]
    return root
