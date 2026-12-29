"""Настройки приложения: бэкенд генерации, данные ученика, промпты.

Хранятся в ``%APPDATA%\\TutorTranscript\\settings.json`` (Windows) и рядом с
программой на других системах. Все поля имеют разумные умолчания, поэтому
файл может вообще отсутствовать — программа тогда работает «из коробки».

Генерация материалов локальная и не требует ключей по умолчанию: используется
Ollama (локальный LLM-сервер) с моделью ``qwen2.5:7b``. Облачный DeepSeek —
опционально, только если пользователь сам впишет свой API-ключ.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Optional

from . import prompts
from .config import settings_path

#: Допустимые бэкенды генерации.
BACKENDS: list[str] = ["ollama", "deepseek", "gigachat", "stub"]


@dataclass
class Settings:
    """Все пользовательские настройки в одном месте."""

    # --- бэкенд генерации ---
    backend: str = "ollama"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    deepseek_api_key: str = ""
    deepseek_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    gigachat_auth_key: str = ""     # Authorization key из личного кабинета GigaChat
    gigachat_scope: str = "GIGACHAT_API_PERS"
    gigachat_model: str = "GigaChat"
    #: Файл корневого сертификата Минцифры (скачивается с Госуслуг). Пусто = искать
    #: рядом с данными программы (gigachat_root_ca.crt).
    gigachat_ca_file: str = ""
    #: Запасной вариант: не проверять сертификат сервера GigaChat (менее безопасно).
    gigachat_insecure_tls: bool = False

    # --- данные ученика (предмет, тему и дату программа определяет сама) ---
    student_name: str = ""
    student_grade: str = ""

    # --- параметры генерации ---
    temperature: float = 0.35
    generate_materials: bool = True

    # --- переопределённые промпты (пусто = брать умолчания из prompts.py) ---
    notes_prompt: str = ""
    report_prompt: str = ""

    # ------------------------------------------------------------------ #
    def effective_notes_prompt(self) -> str:
        return self.notes_prompt.strip() or prompts.NOTES_SYSTEM_PROMPT

    def effective_report_prompt(self) -> str:
        return self.report_prompt.strip() or prompts.REPORT_SYSTEM_PROMPT

    def as_dict(self) -> dict:
        return asdict(self)


def load_settings(path: Optional[str | Path] = None) -> Settings:
    """Читает настройки; при отсутствии/ошибке файла возвращает умолчания."""

    p = Path(path) if path else settings_path()
    if not p.exists():
        return Settings()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return Settings()
    if not isinstance(data, dict):
        return Settings()
    known = {f.name for f in fields(Settings)}
    filtered = {k: v for k, v in data.items() if k in known}
    try:
        return Settings(**filtered)
    except Exception:
        return Settings()


def save_settings(settings: Settings, path: Optional[str | Path] = None) -> Path:
    """Сохраняет настройки на диск и возвращает путь к файлу."""

    p = Path(path) if path else settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(settings.as_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return p


#: Недопустимые в имени файла символы Windows/Unix.
_ILLEGAL = re.compile(r'[\\/:*?"<>|\r\n\t]+')


def sanitize_component(text: str) -> str:
    """Приводит кусок имени файла к безопасному виду (без пробелов и спецсимволов)."""

    if not text:
        return ""
    cleaned = _ILLEGAL.sub("_", str(text)).strip().strip(".")
    cleaned = cleaned.replace(" ", "_")
    return cleaned[:60]
