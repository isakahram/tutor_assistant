"""Тесты автоопределения предмета, темы и даты урока.

Запуск:  python -m unittest tests.test_lesson_info -v
"""

from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tutor_transcript.devices import channel_count  # noqa: E402
from tutor_transcript.lesson_info import (  # noqa: E402
    DEFAULT_TOPIC, INFORMATICS, MATH, PROGRAMMING,
    detect_subject, detect_topic, lesson_date,
)


class TestLessonInfo(unittest.TestCase):
    def test_math_subject(self) -> None:
        text = "Сегодня решаем уравнения и считаем площадь треугольника по теореме."
        self.assertEqual(detect_subject(text), MATH)

    def test_programming_subject(self) -> None:
        text = "Пишем цикл в python, создаём массив и переменную, потом алгоритм сортировки."
        self.assertEqual(detect_subject(text), PROGRAMMING)

    def test_informatics_subject(self) -> None:
        text = "Переведём число в двоичную систему счисления и посчитаем биты в байте."
        self.assertEqual(detect_subject(text), INFORMATICS)

    def test_empty_or_unknown_defaults_to_math(self) -> None:
        self.assertEqual(detect_subject(""), MATH)
        self.assertEqual(detect_subject("Привет, как дела?"), MATH)

    def test_topic_after_marker(self) -> None:
        text = "Здравствуйте. Сегодня разберём стереометрию. Найдём объём призмы."
        # фраза берётся как в расшифровке (падеж не меняем без словаря)
        self.assertEqual(detect_topic(text), "Стереометрию")

    def test_topic_explicit_label(self) -> None:
        self.assertEqual(detect_topic("Тема: квадратные уравнения. Поехали."),
                         "Квадратные уравнения")

    def test_topic_drops_leading_tema_word(self) -> None:
        text = "Сегодня разберем тему Подобия треугольников. Поехали."
        self.assertEqual(detect_topic(text), "Подобия треугольников")

    def test_topic_default_when_missing(self) -> None:
        self.assertEqual(detect_topic("Привет! До встречи."), DEFAULT_TOPIC)

    def test_date_from_recording_time(self) -> None:
        self.assertEqual(lesson_date(datetime(2026, 12, 28, 23, 35)), "28.12.2026")


class TestChannelCount(unittest.TestCase):
    """Регрессия: soundcard на Windows отдаёт channels числом -> не len()."""

    def test_int_channels(self) -> None:
        self.assertEqual(channel_count(2), 2)

    def test_list_channels(self) -> None:
        self.assertEqual(channel_count([0, 1]), 2)

    def test_missing_or_bad_values(self) -> None:
        self.assertEqual(channel_count(None), 0)
        self.assertEqual(channel_count("x"), 0)


class _FakeMic:
    def __init__(self, name, channels, loopback):
        self.name = name
        self.channels = channels          # как на Windows: число
        self.isloopback = loopback


class TestListDevicesRegression(unittest.TestCase):
    """Запуск записи падал на len(int) при составлении списка устройств."""

    def test_list_devices_with_integer_channels(self) -> None:
        import types

        from tutor_transcript import devices

        fake = types.ModuleType("soundcard")
        fake.all_microphones = lambda include_loopback=False: (
            [_FakeMic("Динамики", 2, True)] if include_loopback
            else [_FakeMic("Микрофон", 1, False)])
        fake.default_speaker = lambda: types.SimpleNamespace(name="Динамики")
        fake.default_microphone = lambda: types.SimpleNamespace(name="Микрофон")
        fake.get_microphone = lambda *a, **k: None
        saved = sys.modules.get("soundcard")
        sys.modules["soundcard"] = fake
        try:
            found = devices.list_devices()
            system, mic = devices.choose_sources()
        finally:
            if saved is None:
                sys.modules.pop("soundcard", None)
            else:
                sys.modules["soundcard"] = saved
        self.assertEqual(len(found), 2)
        self.assertEqual(system.channels, 2)
        self.assertEqual(mic.channels, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
