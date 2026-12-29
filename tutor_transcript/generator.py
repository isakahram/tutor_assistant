"""Генерация двух HTML-файлов из расшифровки: конспект и отчёт для родителей.

Цепочка выбора движка (всё локально, без ключей по умолчанию):

1. ``ollama`` — локальная языковая модель через Ollama (http://localhost:11434).
   Модель скачивается один раз (см. install_windows.bat / README).
2. ``deepseek`` / ``gigachat`` — облачные движки, только если пользователь сам
   вписал ключ в настройках.
3. ``template`` — встроенный офлайн-шаблон без языковой модели. Срабатывает,
   если Ollama не запущена: файлы всё равно появляются, но помечаются как
   черновик, и программа явно сообщает об этом.

Ответ модели проверяется: должен быть HTML, без Markdown-обёртки. Иначе —
переход на шаблон, чтобы не отдать родителю мусор.
"""

from __future__ import annotations

import html
import json
import logging
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from . import prompts
from .config import app_data_dir
from .prompts import NOTES_REQUIRED, REPORT_REQUIRED
from .lesson_info import detect_subject, detect_topic, lesson_date
from .settings import Settings, sanitize_component
from .transcriber import unique_path

log = logging.getLogger(__name__)

NOTES_KIND = "notes"
REPORT_KIND = "report"


class GenerationError(RuntimeError):
    """Ошибка генерации, понятная пользователю."""


@dataclass
class LessonMeta:
    """Данные ученика и урока, подставляемые в промпты и имена файлов."""

    student: str = ""
    grade: str = ""
    subject: str = ""
    topic: str = ""
    date: str = ""
    duration: str = ""

    @classmethod
    def from_lesson(cls, settings: Settings, transcript: str,
                    when: Optional[datetime], duration: str = "") -> "LessonMeta":
        """Имя и класс — из настроек; предмет, тема и дата — из занятия."""
        return cls(
            student=settings.student_name.strip(),
            grade=settings.student_grade.strip(),
            subject=detect_subject(transcript),
            topic=detect_topic(transcript),
            date=lesson_date(when),
            duration=duration,
        )


@dataclass
class GeneratedFiles:
    notes_path: Optional[Path] = None
    report_path: Optional[Path] = None
    backend: str = ""                     # какой движок реально сработал
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
#  Движки
# --------------------------------------------------------------------------- #
class Backend:
    name = "base"

    def complete(self, system: str, user: str, temperature: float) -> str:
        raise NotImplementedError


class OllamaBackend(Backend):
    name = "ollama"

    def __init__(self, url: str, model: str, timeout: float = 900.0) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def check(self) -> str:
        """Пустая строка — Ollama готова. Иначе — понятная причина по-русски."""
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:  # noqa: BLE001 - любая ошибка = сервер не отвечает
            return (f"Ollama не отвечает по адресу {self.url}. "
                    "Запустите программу Ollama (значок в трее) и повторите.")
        names = [m.get("name", "") for m in data.get("models", [])]
        if any(n == self.model for n in names):
            return ""
        base = self.model.split(":")[0]
        if any(n.split(":")[0] == base for n in names):
            return (f"в Ollama есть другая версия модели «{base}», а нужна «{self.model}». "
                    f"Выполните: ollama pull {self.model}")
        return (f"модель «{self.model}» не установлена в Ollama. "
                f"Выполните в командной строке: ollama pull {self.model}")

    def is_available(self) -> bool:
        return self.check() == ""

    def complete(self, system: str, user: str, temperature: float) -> str:
        body = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": 16384,
                        "num_predict": 8192},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        return _post_json(f"{self.url}/api/chat", body, {}, self.timeout)["message"]["content"]


class DeepSeekBackend(Backend):
    """Опциональный облачный движок. Работает только при наличии ключа."""

    name = "deepseek"

    def __init__(self, api_key: str, url: str, model: str, timeout: float = 900.0) -> None:
        self.api_key = api_key.strip()
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def complete(self, system: str, user: str, temperature: float) -> str:
        if not self.api_key:
            raise GenerationError("не задан API-ключ DeepSeek")
        body = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = _post_json(f"{self.url}/chat/completions", body, headers, self.timeout)
        return data["choices"][0]["message"]["content"]


#: Имя файла сертификата Минцифры по умолчанию (в папке данных программы).
GIGACHAT_CA_NAME = "gigachat_root_ca.crt"

SSL_HINT = (
    "не удалось проверить сертификат сервера Сбера. Два способа исправить:\n"
    "1) скачайте сертификат по ссылке из документации Сбера "
    "https://gu-st.ru/content/lending/russian_trusted_root_ca_pem.crt (вход не нужен), "
    "сохраните файл как gigachat_root_ca.crt в папку %APPDATA%\\TutorTranscript "
    "или укажите его в «Настройках» (поле «Сертификат Минцифры»);\n"
    "2) в «Настройках» включите «Не проверять сертификат GigaChat» (менее безопасно)."
)


def gigachat_ssl_context(ca_file: str = "", insecure: bool = False) -> ssl.SSLContext:
    """Контекст TLS для GigaChat: стандартная проверка + корень Минцифры.

    Проверка сертификатов не отключается. Корень Минцифры добавляется только
    в контекст запросов к GigaChat; остальные соединения программы его не знают.
    """
    if insecure:
        log.warning("Проверка сертификата GigaChat отключена пользователем (небезопасно)")
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        return context
    context = ssl.create_default_context()
    path = Path(ca_file) if ca_file.strip() else app_data_dir() / GIGACHAT_CA_NAME
    if path.exists():
        data = path.read_bytes()
        if b"-----BEGIN" in data:
            context.load_verify_locations(cadata=data.decode("ascii", "ignore"))
        else:  # DER (.cer) — подойдёт и такой
            context.load_verify_locations(cadata=data)
    return context


def _network_error(exc: Exception, service: str) -> GenerationError:
    text = str(exc)
    if "CERTIFICATE_VERIFY_FAILED" in text or "certificate" in text.lower():
        return GenerationError(f"{service}: {SSL_HINT}")
    return GenerationError(f"нет связи с сервисом {service}: {exc}")


class GigaChatBackend(Backend):
    """Опциональный облачный движок GigaChat (Сбер). Работает только с ключом.

    Ключ (Authorization key из личного кабинета) обменивается на временный
    access_token, который живёт около 30 минут. Ключ хранится только в
    settings.json на компьютере пользователя.
    """

    name = "gigachat"
    AUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    CHAT_URL = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"

    def __init__(self, auth_key: str, scope: str, model: str, timeout: float = 900.0,
                 ca_file: str = "", insecure: bool = False) -> None:
        self.auth_key = auth_key.strip()
        self.scope = scope.strip() or "GIGACHAT_API_PERS"
        self.model = model.strip() or "GigaChat"
        self.timeout = timeout
        self.ca_file = ca_file.strip()
        self.insecure = insecure
        self._token: Optional[str] = None

    def _access_token(self) -> str:
        if self._token:
            return self._token
        import uuid

        data = urllib.parse.urlencode({"scope": self.scope}).encode("utf-8")
        req = urllib.request.Request(
            self.AUTH_URL, data=data, method="POST",
            headers={
                "Authorization": f"Basic {self.auth_key}",
                "RqUID": str(uuid.uuid4()),
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
        )
        try:
            context = gigachat_ssl_context(self.ca_file, self.insecure)
            with urllib.request.urlopen(req, timeout=self.timeout, context=context) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise GenerationError(
                f"GigaChat не принял ключ (код {exc.code}) — проверьте ключ и область доступа") from exc
        except (urllib.error.URLError, OSError, ssl.SSLError) as exc:
            raise _network_error(exc, "GigaChat") from exc
        token = payload.get("access_token")
        if not token:
            raise GenerationError("GigaChat не вернул токен доступа")
        self._token = token
        return token

    def complete(self, system: str, user: str, temperature: float) -> str:
        if not self.auth_key:
            raise GenerationError("не задан ключ GigaChat")
        body = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        headers = {"Authorization": f"Bearer {self._access_token()}"}
        data = _post_json(self.CHAT_URL, body, headers, self.timeout,
                          context=gigachat_ssl_context(self.ca_file, self.insecure),
                          service="GigaChat")
        return data["choices"][0]["message"]["content"]


def _post_json(url: str, body: dict, headers: dict, timeout: float,
               context: Optional[ssl.SSLContext] = None, service: str = "сервис") -> dict:
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, method="POST",
        headers={"Content-Type": "application/json; charset=utf-8", **headers},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=context) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise GenerationError(f"{service} ответил ошибкой {exc.code}") from exc
    except (urllib.error.URLError, OSError, ssl.SSLError) as exc:
        raise _network_error(exc, service) from exc
    except (ValueError, KeyError, IndexError) as exc:
        raise GenerationError("сервис вернул неожиданный ответ") from exc


# --------------------------------------------------------------------------- #
#  Проверка и очистка ответа модели
# --------------------------------------------------------------------------- #
_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n?|\n?```\s*$", re.MULTILINE)


def clean_html(raw: str) -> Optional[str]:
    """Возвращает HTML без Markdown-обёртки или ``None``, если это не HTML."""

    if not raw:
        return None
    text = _FENCE.sub("", raw.strip()).strip()
    lowered = text.lower()
    start = lowered.find("<!doctype html")
    if start == -1:
        start = lowered.find("<html")
    if start == -1:
        return None
    text = text[start:]
    if "</html>" not in text.lower():
        text += "\n</html>"
    return text


# --------------------------------------------------------------------------- #
#  Офлайн-шаблон (резерв без языковой модели)
# --------------------------------------------------------------------------- #
_STYLE = """
body{margin:0;font-family:'Segoe UI',Arial,sans-serif;background:linear-gradient(135deg,#1e1b4b,#7c3aed 45%,#0ea5e9);
min-height:100vh;color:#1f2937;padding:32px}
.wrap{max-width:860px;margin:0 auto;background:#fff;border-radius:24px;box-shadow:0 20px 60px rgba(0,0,0,.3);overflow:hidden}
header{padding:32px;background:linear-gradient(90deg,#7c3aed,#0ea5e9);color:#fff}
header h1{margin:0 0 8px;font-size:28px}header p{margin:0;opacity:.9}
section{padding:24px 32px;border-bottom:1px solid #e5e7eb}
section h2{margin:0 0 12px;color:#6d28d9}
.card{background:#f5f3ff;border-left:5px solid #7c3aed;padding:12px 16px;border-radius:12px;margin:8px 0}
.note{background:#fef9c3;border-left-color:#eab308}
.warn{background:#fee2e2;color:#991b1b;padding:10px 16px;font-size:14px}
button.dl{position:fixed;top:16px;right:16px;background:#7c3aed;color:#fff;border:0;border-radius:12px;padding:10px 16px;cursor:pointer;font-size:15px}
"""

_DOWNLOAD_JS = (
    "(()=>{const b=new Blob([document.documentElement.outerHTML],{type:'text/html'});"
    "const a=document.createElement('a');a.href=URL.createObjectURL(b);"
    "a.download=%r;a.click();})()"
)


def _sentences(transcript: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", transcript)
    return [p.strip() for p in parts if len(p.strip()) > 3]


def _page(title: str, body: str, filename: str) -> str:
    js = _DOWNLOAD_JS % filename
    return (
        "<!DOCTYPE html>\n<html lang=\"ru\"><head><meta charset=\"utf-8\">"
        f"<title>{html.escape(title)}</title>"
        f"<style>{_STYLE}</style></head><body>"
        f"<button class=\"dl\" onclick=\"{html.escape(js, quote=True)}\">⬇ Скачать</button>"
        f"<div class=\"wrap\">{body}</div></body></html>"
    )


def template_notes(transcript: str, meta: LessonMeta, filename: str) -> str:
    items = "".join(f"<div class=\"card\">{html.escape(s)}</div>" for s in _sentences(transcript)[:80])
    body = (
        f"<header><h1>Конспект по занятию</h1>"
        f"<p>{html.escape(meta.student or 'Ученик')} · {html.escape(meta.grade or '')} · "
        f"{html.escape(meta.subject)} · {html.escape(meta.topic)} · {html.escape(meta.date)}</p></header>"
        "<div class=\"warn\">Черновик: локальная модель не ответила, текст не обработан. "
        "Этот файл — расшифровка занятия без структуры. Запустите Ollama и создайте материалы заново.</div>"
        f"<section><h2>Текст занятия (без обработки)</h2>{items or '<p>Текст не распознан.</p>'}</section>"
    )
    return _page("Конспект по занятию", body, filename)


def template_report(transcript: str, meta: LessonMeta, filename: str) -> str:
    sents = _sentences(transcript)
    preview = "".join(f"<div class=\"card\">{html.escape(s)}</div>" for s in sents[:12])
    body = (
        f"<header><h1>Отчёт по уроку</h1>"
        f"<p>{html.escape(meta.student or 'Ученик')} · {html.escape(meta.grade or '')} · "
        f"{html.escape(meta.subject)} · {html.escape(meta.date)}</p></header>"
        "<div class=\"warn\">Черновик: локальная модель не ответила. Разделы ниже заполнит "
        "репетитор вручную; здесь — текст расшифровки без обработки.</div>"
        "<section><h2>1. Что изучили / решили</h2>"
        f"{preview or '<p>Текст не распознан.</p>'}</section>"
        "<section><h2>2. Зачем мы это прошли</h2><p><i>— заполнить вручную —</i></p></section>"
        "<section><h2>3. Как справился ученик</h2><p><i>— заполнить вручную —</i></p></section>"
        "<section><h2>4. Как работал на уроке</h2><p><i>— заполнить вручную —</i></p></section>"
    )
    return _page("Отчёт по уроку", body, filename)


# --------------------------------------------------------------------------- #
#  Главный класс
# --------------------------------------------------------------------------- #
def build_user_text(meta: LessonMeta, transcript: str) -> str:
    return prompts.build_user_text(meta, transcript, meta.duration)


def output_filenames(meta: LessonMeta) -> tuple[str, str]:
    """Имена файлов по образцу из промпта: ``Конспект_Имя_Класс_Тема_Предмет_Дата.html``."""

    parts = [
        sanitize_component(meta.student) or "Ученик",
        sanitize_component(meta.grade),
        sanitize_component(meta.topic),
        sanitize_component(meta.subject),
        sanitize_component(meta.date),
    ]
    tail = "_".join(p for p in parts if p)
    return f"Конспект_{tail}.html", f"Отчёт_{tail}.html"


class Generator:
    """Создаёт конспект и отчёт; сам выбирает доступный движок."""

    def __init__(self, settings: Settings,
                 on_status: Optional[Callable[[str], None]] = None) -> None:
        self.settings = settings
        self._on_status = on_status or (lambda msg: None)

    def _say(self, msg: str) -> None:
        log.info(msg)
        self._on_status(msg)

    def pick_backend(self) -> Backend:
        s = self.settings
        if s.backend == "deepseek" and s.deepseek_api_key.strip():
            return DeepSeekBackend(s.deepseek_api_key, s.deepseek_url, s.deepseek_model)
        if s.backend == "gigachat" and s.gigachat_auth_key.strip():
            return GigaChatBackend(s.gigachat_auth_key, s.gigachat_scope, s.gigachat_model,
                                   ca_file=s.gigachat_ca_file,
                                   insecure=s.gigachat_insecure_tls)
        if s.backend == "stub":
            return _TemplateBackend()
        return OllamaBackend(s.ollama_url, s.ollama_model)

    def generate(self, transcript: str, meta: LessonMeta, out_dir: Path) -> GeneratedFiles:
        result = GeneratedFiles()
        if not transcript.strip():
            raise GenerationError("расшифровка пустая — материалы не создаются")

        backend = self.pick_backend()
        if isinstance(backend, OllamaBackend):
            reason = backend.check()
            if reason:
                result.warnings.append(
                    f"Локальная модель недоступна: {reason} "
                    "Пока создан черновик по шаблону — без обработки текста.")
                backend = _TemplateBackend()
        result.backend = backend.name

        notes_name, report_name = output_filenames(meta)
        user_text = build_user_text(meta, transcript)

        self._say("Пишу конспект для ученика…")
        result.notes_path = self._make(
            backend, NOTES_KIND, self.settings.effective_notes_prompt(),
            user_text, transcript, meta, out_dir, notes_name, result)

        self._say("Пишу отчёт для родителей…")
        result.report_path = self._make(
            backend, REPORT_KIND, self.settings.effective_report_prompt(),
            user_text, transcript, meta, out_dir, report_name, result)
        return result

    def _make(self, backend: Backend, kind: str, system: str, user_text: str,
              transcript: str, meta: LessonMeta, out_dir: Path, filename: str,
              result: GeneratedFiles) -> Path:
        html_text: Optional[str] = None
        if not isinstance(backend, _TemplateBackend):
            html_text = self._ask_model(backend, kind, system, user_text, result)
        if html_text is None:
            builder = template_notes if kind == NOTES_KIND else template_report
            html_text = builder(transcript, meta, filename)

        out_dir.mkdir(parents=True, exist_ok=True)
        path = unique_path(out_dir, filename)
        path.write_text(html_text, encoding="utf-8")
        log.info("сохранён файл: %s", path)
        return path


    def _ask_model(self, backend: Backend, kind: str, system: str, user_text: str,
                   result: GeneratedFiles) -> Optional[str]:
        """Просит модель, проверяет разделы; при нехватке повторяет запрос один раз."""
        required = REPORT_REQUIRED if kind == REPORT_KIND else NOTES_REQUIRED
        best: Optional[str] = None
        missing: list[str] = []
        for attempt in (1, 2):
            text = user_text
            if attempt == 2:
                hint = ", ".join(f"«{m}»" for m in missing)
                text += ("\n\nВНИМАНИЕ: в прошлом ответе не хватало разделов: "
                         f"{hint}. Обязательно добавь их, с этими заголовками.")
                self._say(f"Дописываю разделы ({kind}): не хватало {len(missing)}…")
            try:
                raw = backend.complete(system, text, self.settings.temperature)
            except GenerationError as exc:
                result.warnings.append(f"{kind}: {exc} — использован шаблон")
                return None
            candidate = clean_html(raw)
            if candidate is None:
                missing = list(required)
                continue
            best = candidate
            missing = missing_sections(candidate, required)
            if not missing:
                return best
        if best is not None:
            result.warnings.append(
                f"{kind}: модель не добавила разделы {', '.join(missing)} — "
                "проверьте файл перед отправкой.")
        else:
            result.warnings.append(f"{kind}: модель вернула не HTML — использован шаблон")
        return best


def missing_sections(html_text: str, required: tuple) -> list[str]:
    """Какие из обязательных разделов не найдены в HTML (сравнение без регистра)."""
    lowered = html_text.lower()
    return [item for item in required if item.lower() not in lowered]


class _TemplateBackend(Backend):
    name = "template"

    def complete(self, system: str, user: str, temperature: float) -> str:  # pragma: no cover
        raise GenerationError("шаблонный режим не использует модель")
