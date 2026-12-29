"""Тесты генерации материалов: промпты, движки, очистка HTML, имена файлов.

Сеть не нужна: Ollama подменяется заглушкой, шаблонный режим работает офлайн.

Запуск:  python -m unittest tests.test_generator -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tutor_transcript import generator as gen  # noqa: E402
from tutor_transcript import prompts  # noqa: E402
from tutor_transcript.settings import (  # noqa: E402
    Settings, load_settings, sanitize_component, save_settings,
)

TRANSCRIPT = ("Сегодня разберём стереометрию. Найдём объём призмы. "
              "Домашнее задание: задачи 12 и 14.")


def _meta() -> gen.LessonMeta:
    return gen.LessonMeta(student="Егор", grade="11", subject="Математика",
                          topic="Стереометрия", date="28.12.2026", duration="00:45:00")


class TestPrompts(unittest.TestCase):
    def test_prompts_have_required_sections(self) -> None:
        self.assertIn("Конспект по занятию", prompts.NOTES_SYSTEM_PROMPT)
        self.assertIn("Скачать", prompts.NOTES_SYSTEM_PROMPT)
        for section in ("Что изучили", "Зачем", "Как справился", "Как работал"):
            self.assertIn(section, prompts.REPORT_SYSTEM_PROMPT)
        self.assertIn("мужского", prompts.REPORT_SYSTEM_PROMPT)

    def test_user_text_carries_metadata_and_transcript(self) -> None:
        system, user = prompts.build_prompt("report", TRANSCRIPT, _meta())
        self.assertEqual(system, prompts.REPORT_SYSTEM_PROMPT)
        self.assertIn("Имя ученика: Егор", user)
        self.assertIn("Класс: 11", user)
        self.assertIn("Тема занятия: Стереометрия", user)
        self.assertIn("объём призмы", user)

    def test_empty_meta_uses_dashes(self) -> None:
        text = prompts.build_user_text(gen.LessonMeta(), "текст")
        self.assertIn("Имя ученика: —", text)


class TestCleanHtml(unittest.TestCase):
    def test_strips_markdown_fence(self) -> None:
        raw = "```html\n<!DOCTYPE html><html><body>x</body></html>\n```"
        cleaned = gen.clean_html(raw)
        self.assertTrue(cleaned.startswith("<!DOCTYPE html>"))
        self.assertNotIn("```", cleaned)

    def test_drops_text_before_html(self) -> None:
        cleaned = gen.clean_html("Вот ваш конспект:\n<html><body>ok</body></html>")
        self.assertTrue(cleaned.lower().startswith("<html"))

    def test_rejects_non_html(self) -> None:
        self.assertIsNone(gen.clean_html("Просто текст без разметки"))
        self.assertIsNone(gen.clean_html(""))


class TestFilenames(unittest.TestCase):
    def test_format_matches_prompt_example(self) -> None:
        notes, report = gen.output_filenames(_meta())
        self.assertEqual(notes, "Конспект_Егор_11_Стереометрия_Математика_28.12.2026.html")
        self.assertEqual(report, "Отчёт_Егор_11_Стереометрия_Математика_28.12.2026.html")

    def test_unsafe_characters_removed(self) -> None:
        self.assertNotIn("/", sanitize_component("a/b:c*"))
        self.assertEqual(sanitize_component("Иван Петров"), "Иван_Петров")


class TestGeneration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_template_mode_writes_two_html_files(self) -> None:
        settings = Settings(backend="stub")
        result = gen.Generator(settings).generate(TRANSCRIPT, _meta(), self.out)
        self.assertEqual(result.backend, "template")
        for path in (result.notes_path, result.report_path):
            self.assertTrue(path.exists())
            self.assertEqual(path.suffix, ".html")
            text = path.read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE html>", text)
            self.assertIn("Скачать", text)
            self.assertIn("Егор", text)
        self.assertIn("объём призмы", result.notes_path.read_text(encoding="utf-8"))

    def test_bad_model_answer_falls_back_to_template(self) -> None:
        class _Bad(gen.OllamaBackend):
            def check(self) -> str:
                return ""

            def complete(self, system, user, temperature):
                return "Извините, я не могу это сделать."

        class _Gen(gen.Generator):
            def pick_backend(self):
                return _Bad("http://x", "m")

        result = _Gen(Settings()).generate(TRANSCRIPT, _meta(), self.out)
        self.assertTrue(any("не HTML" in w for w in result.warnings))
        self.assertTrue(result.notes_path.exists())

    def test_model_html_is_saved_as_is(self) -> None:
        html_text = ("<!DOCTYPE html><html><body><h1>Конспект</h1>"
                     "<h2>Опорные факты</h2><h2>Разбор задач</h2>"
                     "<h2>Организационные моменты</h2></body></html>")

        class _Good(gen.OllamaBackend):
            def check(self) -> str:
                return ""

            def complete(self, system, user, temperature):
                return "```html\n" + html_text + "\n```"

        class _Gen(gen.Generator):
            def pick_backend(self):
                return _Good("http://x", "m")

        result = _Gen(Settings()).generate(TRANSCRIPT, _meta(), self.out)
        self.assertEqual(result.notes_path.read_text(encoding="utf-8"), html_text)

    def test_unavailable_ollama_warns_and_uses_template(self) -> None:
        settings = Settings(backend="ollama", ollama_url="http://127.0.0.1:9")
        result = gen.Generator(settings).generate(TRANSCRIPT, _meta(), self.out)
        self.assertEqual(result.backend, "template")
        self.assertTrue(any("Ollama" in w for w in result.warnings))

    def test_second_run_does_not_overwrite(self) -> None:
        settings = Settings(backend="stub")
        first = gen.Generator(settings).generate(TRANSCRIPT, _meta(), self.out)
        second = gen.Generator(settings).generate(TRANSCRIPT, _meta(), self.out)
        self.assertNotEqual(first.notes_path, second.notes_path)

    def test_empty_transcript_is_refused(self) -> None:
        with self.assertRaises(gen.GenerationError):
            gen.Generator(Settings(backend="stub")).generate("  ", _meta(), self.out)

    def test_deepseek_without_key_is_not_used(self) -> None:
        settings = Settings(backend="deepseek", deepseek_api_key="")
        backend = gen.Generator(settings).pick_backend()
        self.assertIsInstance(backend, gen.OllamaBackend)

    def test_deepseek_with_key_is_used(self) -> None:
        settings = Settings(backend="deepseek", deepseek_api_key="sk-test")
        backend = gen.Generator(settings).pick_backend()
        self.assertIsInstance(backend, gen.DeepSeekBackend)


class TestGigaChat(unittest.TestCase):
    def test_gigachat_without_key_is_not_used(self) -> None:
        backend = gen.Generator(Settings(backend="gigachat", gigachat_auth_key="")).pick_backend()
        self.assertIsInstance(backend, gen.OllamaBackend)

    def test_gigachat_with_key_is_used(self) -> None:
        backend = gen.Generator(Settings(backend="gigachat", gigachat_auth_key="x")).pick_backend()
        self.assertIsInstance(backend, gen.GigaChatBackend)
        self.assertEqual(backend.model, "GigaChat")

    def test_gigachat_error_falls_back_to_template(self) -> None:
        class _Failing(gen.GigaChatBackend):
            def complete(self, system, user, temperature):
                raise gen.GenerationError("нет связи с GigaChat")

        class _Gen(gen.Generator):
            def pick_backend(self):
                return _Failing("key", "GIGACHAT_API_PERS", "GigaChat")

        with tempfile.TemporaryDirectory() as tmp:
            result = _Gen(Settings()).generate(TRANSCRIPT, _meta(), Path(tmp))
            self.assertTrue(result.notes_path.exists())
            self.assertTrue(any("GigaChat" in w for w in result.warnings))


class TestSectionCheck(unittest.TestCase):
    REPORT_OK = ("<h2>1. Что изучили / решили</h2><h2>2. Зачем мы это прошли</h2>"
                 "<h2>3. Как справился ученик</h2><h2>4. Как работал на уроке</h2>")

    def test_all_sections_found(self) -> None:
        self.assertEqual(gen.missing_sections(self.REPORT_OK, gen.REPORT_REQUIRED), [])

    def test_missing_section_reported(self) -> None:
        partial = "<h2>1. Что изучили / решили</h2>"
        missing = gen.missing_sections(partial, gen.REPORT_REQUIRED)
        self.assertIn("Как работал на уроке", missing)
        self.assertNotIn("Что изучили", missing)

    def test_incomplete_answer_is_retried_once(self) -> None:
        from tutor_transcript import prompts

        report_calls = []
        notes_html = ("<!DOCTYPE html><html><h2>🔑 Опорные факты</h2><h2>🧩 Разбор задач</h2>"
                      "<h2>📌 Организационные моменты</h2></html>")

        class _Twice(gen.OllamaBackend):
            def check(self) -> str:
                return ""

            def complete(self, system, user, temperature):
                if system != prompts.REPORT_SYSTEM_PROMPT:
                    return notes_html
                report_calls.append(user)
                if len(report_calls) == 1:
                    return "<!DOCTYPE html><html><h2>1. Что изучили / решили</h2></html>"
                return "<!DOCTYPE html><html>" + TestSectionCheck.REPORT_OK + "</html>"

        class _Gen(gen.Generator):
            def pick_backend(self):
                return _Twice("http://x", "m")

        with tempfile.TemporaryDirectory() as tmp:
            result = _Gen(Settings()).generate(TRANSCRIPT, _meta(), Path(tmp))
            report = result.report_path.read_text(encoding="utf-8")
        self.assertIn("Как работал на уроке", report)
        self.assertEqual(len(report_calls), 2)
        self.assertIn("ВНИМАНИЕ", report_calls[1])
        self.assertFalse(any("разделов" in w for w in result.warnings))

    def test_ollama_reasons_are_human(self) -> None:
        dead = gen.OllamaBackend("http://127.0.0.1:9", "qwen2.5:7b")
        self.assertIn("не отвечает", dead.check())


class TestGigaChatCertificate(unittest.TestCase):
    """GigaChat не должен падать молча: сертификат Минцифры и понятное сообщение."""

    def test_ssl_failure_gives_actionable_message(self) -> None:
        import ssl
        import urllib.error
        from unittest import mock

        error = urllib.error.URLError(
            ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] self-signed"))
        backend = gen.GigaChatBackend("key", "GIGACHAT_API_PERS", "GigaChat")
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(gen.GenerationError) as ctx:
                backend.complete("sys", "user", 0.3)
        self.assertIn("Минцифры", str(ctx.exception))
        self.assertIn("gigachat_root_ca.crt", str(ctx.exception))

    def test_context_without_ca_file_is_default_and_verifying(self) -> None:
        import ssl

        context = gen.gigachat_ssl_context(str(Path(tempfile.mkdtemp()) / "none.crt"))
        self.assertIsInstance(context, ssl.SSLContext)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)

    def test_insecure_option_disables_verification_only_when_set(self) -> None:
        import ssl

        ctx = gen.gigachat_ssl_context("", insecure=True)
        self.assertEqual(ctx.verify_mode, ssl.CERT_NONE)
        self.assertFalse(ctx.check_hostname)
        strict = gen.gigachat_ssl_context("", insecure=False)
        self.assertEqual(strict.verify_mode, ssl.CERT_REQUIRED)

    def test_ca_file_setting_is_passed_to_backend(self) -> None:
        settings = Settings(backend="gigachat", gigachat_auth_key="x",
                            gigachat_ca_file="C:/certs/root.cer")
        backend = gen.Generator(settings).pick_backend()
        self.assertEqual(backend.ca_file, "C:/certs/root.cer")


class TestSettingsFile(unittest.TestCase):
    def test_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            save_settings(Settings(student_name="Анна", backend="stub"), path)
            loaded = load_settings(path)
            self.assertEqual(loaded.student_name, "Анна")
            self.assertEqual(loaded.backend, "stub")

    def test_missing_or_broken_file_gives_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_settings(Path(tmp) / "none.json").backend, "ollama")
            broken = Path(tmp) / "broken.json"
            broken.write_text("{не json", encoding="utf-8")
            self.assertEqual(load_settings(broken).backend, "ollama")

    def test_unknown_keys_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.json"
            path.write_text('{"student_name": "Лев", "чужое": 1}', encoding="utf-8")
            self.assertEqual(load_settings(path).student_name, "Лев")


if __name__ == "__main__":
    unittest.main(verbosity=2)
