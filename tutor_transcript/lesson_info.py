"""Автоматическое определение предмета, темы и даты урока по расшифровке.

Репетитор больше не заполняет предмет, тему и дату вручную: они берутся из
текста занятия и времени записи. Имя и класс по-прежнему задаются в настройках,
их по расшифровке угадать нельзя.

Алгоритм намеренно простой и предсказуемый (подсчёт ключевых слов и поиск
фраз вида «разберём …»). Если данных мало — ставятся безопасные значения,
а репетитор может поправить их в имени файла, открыв файл в редакторе.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

MATH = "Математика"
INFORMATICS = "Информатика"
PROGRAMMING = "Программирование"
DEFAULT_TOPIC = "Занятие"

_MATH_STEMS = (
    "уравн", "дроб", "процент", "геометр", "призм", "пирамид", "цилиндр",
    "конус", "сфер", "объ[её]м", "площад", "треуголь", "теорем", "производн",
    "интеграл", "логарифм", "синус", "косинус", "корен", "степен", "функци",
    "график", "вектор", "многочлен", "неравенств", "прогресси", "тригонометр",
    "парабол", "окружност", "алгебр", "выражен",
)
_PROGRAMMING_STEMS = (
    "программ", "python", "питон", "алгоритм", "цикл", "массив", "переменн",
    "код", "pascal", "паскал", "c\\+\\+",
    "javascript", "html", "список", "словар", "рекурс", "сортировк",
)
_INFORMATICS_STEMS = (
    "информат", "двоичн", "бит", "систем счисления", "байт", "сеть", "сети",
    "процессор", "память", "файл", "таблиц", "база данных", "excel",
)

_TOPIC_PATTERN = re.compile(
    r"(?:разберём|разберем|разберу|разбираем|разбирали|изучаем|изучим|изучали|"
    r"решаем|решим|решали|повторим|повторяем|повторили|тема(?:\s+урока)?\s*[:\-])"
    r"\s+([^.!?\n]{3,90})",
    re.IGNORECASE,
)


def _count(text: str, stems: tuple) -> int:
    total = 0
    for stem in stems:
        total += len(re.findall(r"(?<![а-яёa-z])" + stem, text, re.IGNORECASE))
    return total


def detect_subject(transcript: str) -> str:
    """Предмет по ключевым словам. При равенстве — математика."""
    text = transcript or ""
    scores = {
        MATH: _count(text, _MATH_STEMS),
        PROGRAMMING: _count(text, _PROGRAMMING_STEMS),
        INFORMATICS: _count(text, _INFORMATICS_STEMS),
    }
    best = max(scores, key=lambda name: (scores[name], name == MATH))
    return best if scores[best] > 0 else MATH


def detect_topic(transcript: str) -> str:
    """Тема: фраза после слов «разберём», «изучаем», «тема:» и т. п."""
    match = _TOPIC_PATTERN.search(transcript or "")
    if not match:
        return DEFAULT_TOPIC
    topic = re.sub(r"\s+", " ", match.group(1)).strip(" ,;-")
    topic = re.sub(r"^(?:тему|тема|теме)\s+", "", topic, flags=re.IGNORECASE)
    topic = re.sub(r"\s*\d{1,2}[.:]\d{2}.*$", "", topic).strip()  # отрезаем время
    if not topic:
        return DEFAULT_TOPIC
    return topic[:1].upper() + topic[1:]


def lesson_date(when: Optional[datetime]) -> str:
    """Дата урока ДД.ММ.ГГГГ — по времени записи (сегодня, если времени нет)."""
    return (when or datetime.now()).strftime("%d.%m.%Y")
