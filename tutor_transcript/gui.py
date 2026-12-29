"""Окно программы: запись → расшифровка → конспект и отчёт в один щелчок.

Кнопки:

* **Старт** — начинает запись (микрофон + системный звук);
* **Пауза** — приостанавливает, повторное нажатие продолжает;
* **Стоп** — останавливает запись и САМА запускает цепочку: расшифровка →
  конспект (HTML) → отчёт для родителей (HTML). Никаких действий после Стоп.

Когда всё готово, появляются две кнопки: «Скачать конспект» и «Скачать отчёт».
Статус (запись / пауза / обработка / готово) виден всё время.

Тяжёлая работа (звук, распознавание, языковая модель) идёт в фоновых потоках;
окно только читает очередь сообщений, поэтому не зависает.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Optional

import customtkinter as ctk

from . import __version__
from .capture import RecordingController, RecordingResult, format_hms
from .config import APP_TITLE, MODEL_SIZE, output_dir
from .devices import describe_runtime
from .generator import GeneratedFiles, Generator, GenerationError, LessonMeta
from .settings import BACKENDS, Settings, load_settings, save_settings
from .transcriber import Progress, Transcriber, TranscriptionError, free_model

log = logging.getLogger(__name__)

#: Цвета интерфейса (тёмная тема с яркими акцентами).
BG_CARD = ("#E9EEF7", "#1B1F2A")
SUCCESS = "#22C55E"
SUCCESS_HOVER = "#16A34A"
PAUSE_COLOR = "#F59E0B"
PAUSE_HOVER = "#D97706"
ACCENT = "#8B5CF6"
ACCENT_HOVER = "#7C3AED"
CYAN = "#06B6D4"
CYAN_HOVER = "#0891B2"
DANGER = "#EF4444"
DANGER_HOVER = "#DC2626"
MUTED = ("#5A5A5A", "#94A3B8")

#: Подписи бэкендов для окна настроек → значение в settings.json.
BACKEND_LABELS = {
    "Локально (Ollama, без интернета)": "ollama",
    "DeepSeek (облако, нужен свой ключ)": "deepseek",
    "GigaChat (облако Сбера, нужен свой ключ)": "gigachat",
    "Только шаблон (без языковой модели)": "stub",
}


def settings_from_form(base: Settings, form: dict) -> Settings:
    """Переносит значения формы настроек в объект Settings.

    Чистая функция — её легко проверять тестами без окна.
    """
    label_to_backend = BACKEND_LABELS
    backend = label_to_backend.get(str(form.get("backend", "")), base.backend)
    data = base.as_dict()
    data.update({
        "student_name": str(form.get("student_name", "")).strip(),
        "student_grade": str(form.get("student_grade", "")).strip(),
        "ollama_model": str(form.get("ollama_model", "")).strip() or base.ollama_model,
        "deepseek_api_key": str(form.get("deepseek_api_key", "")).strip(),
        "gigachat_auth_key": str(form.get("gigachat_auth_key", "")).strip(),
        "backend": backend if backend in BACKENDS else base.backend,
        "gigachat_ca_file": str(form.get("gigachat_ca_file", "")).strip(),
        "gigachat_insecure_tls": bool(form.get("gigachat_insecure_tls", False)),
        "generate_materials": bool(form.get("generate_materials", True)),
    })
    return Settings(**data)


class App(ctk.CTk):
    """Главное (и единственное) окно."""

    # ------------------------------------------------------------------ #
    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.title(f"{APP_TITLE} {__version__}")
        self.geometry("640x760")
        self.resizable(False, False)
        apply_window_icon(self)

        # --- состояние ---
        self.controller: Optional[RecordingController] = None
        self.recording_result: Optional[RecordingResult] = None
        self.transcriber: Optional[Transcriber] = None
        self.worker: Optional[threading.Thread] = None
        self.events: "queue.Queue[tuple]" = queue.Queue()
        self.last_transcript: Optional[Path] = None
        self.last_notes: Optional[Path] = None
        self.last_report: Optional[Path] = None
        self._failed = False
        self._busy = False        # идёт остановка / обработка
        self._closing = False
        self.settings: Settings = load_settings()

        self._build_ui()
        self._set_state("idle")
        self._refresh_student_label()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(150, self._poll_events)
        self.after(250, self._tick)

        self._log(f"Файлы сохраняются в: {output_dir()}")
        # проверка окружения и загрузка модели — в фоне, чтобы окно
        # появлялось мгновенно; к концу занятия модель уже в памяти
        threading.Thread(target=self._prepare, daemon=True).start()

    # ------------------------------------------------------------------ #
    #  Интерфейс
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(18, 0))
        ctk.CTkLabel(
            header, text="🎓  " + APP_TITLE,
            font=ctk.CTkFont(size=22, weight="bold"), anchor="w",
        ).grid(row=0, column=0, sticky="w")
        self.student_label = ctk.CTkLabel(
            header, text="", font=ctk.CTkFont(size=12),
            text_color=MUTED, anchor="w",
        )
        self.student_label.grid(row=1, column=0, sticky="w")

        self.timer_label = ctk.CTkLabel(
            self, text="00:00:00", font=ctk.CTkFont(size=60, weight="bold"),
        )
        self.timer_label.grid(row=1, column=0, pady=(16, 0))

        # индикатор статуса: цветная «таблетка»
        self.status_label = ctk.CTkLabel(
            self, text="Готов к записи", font=ctk.CTkFont(size=14, weight="bold"),
            text_color=MUTED, fg_color=BG_CARD, corner_radius=16,
            width=380, height=36,
        )
        self.status_label.grid(row=2, column=0, pady=(6, 18))

        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.grid(row=3, column=0, pady=(0, 14))
        for column in range(3):
            buttons.grid_columnconfigure(column, weight=1, uniform="btn")

        self.start_button = ctk.CTkButton(
            buttons, text="●  Старт", width=160, height=56, corner_radius=16,
            font=ctk.CTkFont(size=17, weight="bold"),
            fg_color=SUCCESS, hover_color=SUCCESS_HOVER, command=self.on_start,
        )
        self.start_button.grid(row=0, column=0, padx=6)

        self.pause_button = ctk.CTkButton(
            buttons, text="⏸  Пауза", width=160, height=56, corner_radius=16,
            font=ctk.CTkFont(size=17, weight="bold"),
            fg_color=PAUSE_COLOR, hover_color=PAUSE_HOVER, command=self.on_pause,
        )
        self.pause_button.grid(row=0, column=1, padx=6)

        self.stop_button = ctk.CTkButton(
            buttons, text="■  Стоп", width=160, height=56, corner_radius=16,
            font=ctk.CTkFont(size=17, weight="bold"),
            fg_color=DANGER, hover_color=DANGER_HOVER, command=self.on_stop,
        )
        self.stop_button.grid(row=0, column=2, padx=6)

        # результаты: две кнопки скачивания
        results = ctk.CTkFrame(self, fg_color=BG_CARD, corner_radius=18)
        results.grid(row=4, column=0, sticky="ew", padx=24, pady=(4, 12))
        results.grid_columnconfigure((0, 1), weight=1, uniform="res")
        ctk.CTkLabel(
            results, text="Готовые материалы появятся после «Стоп»",
            font=ctk.CTkFont(size=12), text_color=MUTED,
        ).grid(row=0, column=0, columnspan=2, pady=(12, 6))

        self.notes_button = ctk.CTkButton(
            results, text="📘  Скачать конспект", height=52, corner_radius=14,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color=CYAN, hover_color=CYAN_HOVER, state="disabled",
            command=lambda: self.save_copy(self.last_notes),
        )
        self.notes_button.grid(row=1, column=0, padx=(16, 8), pady=(0, 16), sticky="ew")

        self.report_button = ctk.CTkButton(
            results, text="📊  Скачать отчёт", height=52, corner_radius=14,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color=ACCENT, hover_color=ACCENT_HOVER, state="disabled",
            command=lambda: self.save_copy(self.last_report),
        )
        self.report_button.grid(row=1, column=1, padx=(8, 16), pady=(0, 16), sticky="ew")

        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.grid(row=5, column=0, pady=(0, 10))
        self.settings_button = ctk.CTkButton(
            bottom, text="⚙  Настройки", width=160, height=34,
            fg_color="transparent", border_width=1, command=self.open_settings,
        )
        self.settings_button.grid(row=0, column=0, padx=6)

        self.open_button = ctk.CTkButton(
            bottom, text="📁  Открыть папку", width=160, height=34,
            fg_color="transparent", border_width=1,
            state="normal", command=self.open_folder,
        )
        self.open_button.grid(row=0, column=1, padx=6)

        self.student_info = ctk.CTkLabel(self, text="", font=ctk.CTkFont(size=11),
                                         text_color=MUTED)
        self.student_info.grid(row=6, column=0, pady=(0, 4))

        self.log_box = ctk.CTkTextbox(
            self, height=120, wrap="word", font=ctk.CTkFont(size=12),
        )
        self.log_box.grid(row=7, column=0, sticky="ew", padx=24, pady=(0, 16))
        self.log_box.configure(state="disabled")

    # ------------------------------------------------------------------ #
    def _set_state(self, state: str) -> None:
        """idle / recording / paused / busy (остановка и обработка)."""
        if state == "idle":
            self.start_button.configure(state="normal")
            self.pause_button.configure(state="disabled", text="⏸  Пауза")
            self.stop_button.configure(state="disabled")
        elif state == "recording":
            self.start_button.configure(state="disabled")
            self.pause_button.configure(state="normal", text="⏸  Пауза")
            self.stop_button.configure(state="normal")
        elif state == "paused":
            self.start_button.configure(state="disabled")
            self.pause_button.configure(state="normal", text="▶  Продолжить")
            self.stop_button.configure(state="normal")
        else:  # stopping / processing
            self.start_button.configure(state="disabled")
            self.pause_button.configure(state="disabled")
            self.stop_button.configure(state="disabled")
        self._busy = state in ("stopping", "processing")

    def _set_status(self, text: str, color=MUTED) -> None:
        try:
            self.status_label.configure(text=f"  {text}  ", text_color=color)
        except Exception:  # noqa: BLE001
            pass

    def _refresh_student_label(self) -> None:
        s = self.settings
        parts = [p for p in (s.student_name, s.student_grade) if p]
        text = (" · ".join(parts) + " · предмет и тема определяются автоматически"
                if parts else "Ученик не задан — откройте «Настройки»")
        try:
            self.student_label.configure(text=text)
        except Exception:  # noqa: BLE001
            pass

    def _log(self, message: str) -> None:
        """Добавляет строку в журнал (можно вызывать из любого потока)."""
        self.events.put(("log", message))

    def _log_now(self, message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}\n"
        try:
            self.log_box.configure(state="normal")
            self.log_box.insert("end", line)
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
        except Exception:  # noqa: BLE001 - журнал не должен ломать окно
            pass
        log.info("%s", message)

    # ------------------------------------------------------------------ #
    #  Подготовка: сообщить о библиотеках и загрузить модель
    # ------------------------------------------------------------------ #
    def _prepare(self) -> None:
        try:
            self.events.put(("log", describe_runtime()))
        except Exception as exc:  # noqa: BLE001
            self.events.put(("log", f"не удалось проверить окружение: {exc}"))
        try:
            from .transcriber import preload

            preload(lambda message: self.events.put(("log", message)))
        except Exception as exc:  # noqa: BLE001
            self.events.put(("log", f"модель распознавания ещё не готова: {exc}"))

    # ------------------------------------------------------------------ #
    #  Запись
    # ------------------------------------------------------------------ #
    def on_start(self) -> None:
        if self._busy or (self.controller is not None and self.controller.is_recording):
            return

        controller = RecordingController(on_log=lambda message: self._log(message))
        try:
            wav_path = controller.start()
        except Exception as exc:  # noqa: BLE001
            log.exception("Не удалось начать запись")
            self._log(f"Не удалось начать запись: {exc}")
            messagebox.showerror(
                "Не удалось начать запись",
                f"{exc}\n\nЧто проверить:\n"
                "• микрофон не занят другой программой;\n"
                "• в системе выбраны нужные микрофон и динамики;\n"
                "• подробности — в журнале окна и в app.log.",
                parent=self,
            )
            self._set_state("idle")
            return

        self.controller = controller
        self.recording_result = None
        self._failed = False
        self._clear_results()
        self._set_state("recording")
        self._set_status("●  Идёт запись", SUCCESS)
        self._log(f"Пишу во временный файл: {wav_path}")
        threading.Thread(
            target=self._watch_quiet_start,
            args=(controller, controller.source_keys),
            daemon=True,
        ).start()

    def _watch_quiet_start(self, controller: RecordingController,
                           keys: tuple) -> None:
        """Через 10 секунд предупреждаем, если не слышно ни одного источника."""
        time.sleep(10.0)
        if not controller.is_recording:
            return
        if controller.levels.get("mix") < 0.002:
            labels = {"mic": "микрофон", "loopback": "звук компьютера"}
            silent = [labels.get(key, key) for key in keys
                      if controller.levels.get(key) < 0.002]
            self._log(
                "Похоже, сейчас не слышно: " + (", ".join(silent) or "звук")
                + ". Проверьте устройства и громкость."
            )

    def on_pause(self) -> None:
        controller = self.controller
        if controller is None or not controller.is_recording:
            return
        if controller.toggle_pause():
            self._set_state("paused")
            self._set_status("⏸  Пауза — звук не записывается", PAUSE_COLOR)
        else:
            self._set_state("recording")
            self._set_status("●  Идёт запись", SUCCESS)

    # ------------------------------------------------------------------ #
    #  Стоп → весь конвейер без участия пользователя
    # ------------------------------------------------------------------ #
    def on_stop(self) -> None:
        controller = self.controller
        if controller is None or not controller.is_recording:
            return
        self._set_state("stopping")
        self._set_status("⏳  Останавливаю запись…", ACCENT)
        # настройки фиксируем в момент остановки — дальше они не меняются
        self.settings = load_settings()
        threading.Thread(target=self._stop_and_process, daemon=True).start()

    def _stop_and_process(self) -> None:
        controller = self.controller
        if controller is None:
            self.events.put(("idle", None))
            return
        try:
            result = controller.stop()
        except Exception as exc:  # noqa: BLE001
            log.exception("Ошибка остановки записи")
            self.events.put(("log", f"Ошибка остановки записи: {exc}"))
            self.events.put(("idle", None))
            return

        self.recording_result = result
        for warning in result.warnings:
            self.events.put(("log", "Внимание: " + warning))

        if result.duration < 1.0:
            self.events.put(("log", "Запись почти пустая — обрабатывать нечего."))
            self._cleanup_audio()
            self.events.put(("idle", None))
            return

        self.events.put(("processing", result.duration))
        self._run_pipeline(result)

    def _run_pipeline(self, result: RecordingResult) -> None:
        settings = self.settings
        header = (
            f"Расшифровка занятия — {result.stopped_at.strftime('%d.%m.%Y %H:%M')}\n"
            f"Длительность: {format_hms(result.duration)}"
        )
        target_dir = output_dir()
        transcriber = Transcriber(
            on_progress=lambda progress: self.events.put(("progress", progress)),
            on_status=lambda message: self.events.put(("status", message)),
        )
        self.transcriber = transcriber

        def worker() -> None:
            transcript_text = ""
            saved = False
            try:
                path = transcriber.transcribe_and_save(
                    result.wav_path, target_dir, header=header)
                saved = True
                self.events.put(("transcript", path))
                transcript_text = path.read_text(encoding="utf-8")
            except TranscriptionError as exc:
                self.events.put(("error", str(exc)))
            except Exception as exc:  # noqa: BLE001
                log.error("Ошибка расшифровки:\n%s", traceback.format_exc())
                self.events.put(("error", f"{type(exc).__name__}: {exc}"))

            if saved and settings.generate_materials:
                try:
                    meta = LessonMeta.from_lesson(
                        settings, transcript_text, result.stopped_at,
                        duration=format_hms(result.duration))
                    generator = Generator(
                        settings,
                        on_status=lambda message: self.events.put(("status", message)))
                    files = generator.generate(transcript_text, meta, target_dir)
                    self.events.put(("materials", files))
                except GenerationError as exc:
                    self.events.put(("materials_error", str(exc)))
                except Exception as exc:  # noqa: BLE001
                    log.error("Ошибка генерации:\n%s", traceback.format_exc())
                    self.events.put(("materials_error", f"{type(exc).__name__}: {exc}"))

            # временный WAV нужен только до расшифровки; при ошибке сохраняем
            if saved:
                self._cleanup_audio()
            else:
                self.events.put(("log", f"Запись сохранена: {result.wav_path}"))
            self.events.put(("finished", saved))

        self.worker = threading.Thread(target=worker, name="pipeline", daemon=True)
        self.worker.start()

    def _cleanup_audio(self) -> None:
        """Удаляет временный WAV."""
        result = self.recording_result
        if result is None:
            return
        try:
            if result.wav_path.exists():
                result.wav_path.unlink()
        except Exception as exc:  # noqa: BLE001
            log.debug("Не удалось удалить временный файл: %s", exc)

    # ------------------------------------------------------------------ #
    #  Результаты
    # ------------------------------------------------------------------ #
    def _clear_results(self) -> None:
        self.last_notes = None
        self.last_report = None
        self.notes_button.configure(state="disabled")
        self.report_button.configure(state="disabled")

    def save_copy(self, source: Optional[Path]) -> None:
        """«Скачать»: копирует готовый файл туда, куда выберет пользователь."""
        if source is None or not source.exists():
            messagebox.showerror("Файл не найден",
                                 "Материал ещё не готов или был удалён.", parent=self)
            return
        target = filedialog.asksaveasfilename(
            parent=self,
            title="Сохранить файл",
            initialfile=source.name,
            defaultextension=".html",
            filetypes=[("HTML-страница", "*.html"), ("Все файлы", "*.*")],
        )
        if not target:
            return
        try:
            shutil.copyfile(source, target)
            self._log_now(f"Сохранено: {target}")
        except OSError as exc:
            messagebox.showerror("Не удалось сохранить", str(exc), parent=self)

    def open_settings(self) -> None:
        """Окно настроек: данные ученика, бэкенд генерации, ключ DeepSeek."""
        win = ctk.CTkToplevel(self)
        win.title("Настройки")
        win.geometry("460x720")
        win.resizable(False, False)
        win.grab_set()

        current = self.settings
        fields: dict = {}

        def row(label: str, key: str, value: str, paste: bool = False, browse: bool = False):
            """Поле ввода; для ключей — кнопка «Вставить» из буфера обмена."""
            ctk.CTkLabel(win, text=label, anchor="w").pack(fill="x", padx=24, pady=(10, 0))
            line = ctk.CTkFrame(win, fg_color="transparent")
            line.pack(fill="x", padx=24)
            entry = ctk.CTkEntry(line)
            entry.insert(0, value)
            entry.pack(side="left", fill="x", expand=True)
            if browse:
                def choose_file(target=entry) -> None:
                    chosen = filedialog.askopenfilename(
                        parent=win, title="Файл сертификата Минцифры",
                        filetypes=[("Сертификат", "*.crt *.cer *.pem"), ("Все файлы", "*.*")])
                    if chosen:
                        target.delete(0, "end")
                        target.insert(0, chosen)
                ctk.CTkButton(line, text="Выбрать…", width=90,
                              command=choose_file).pack(side="left", padx=(8, 0))
            if paste:
                def paste_here(target=entry) -> None:
                    try:
                        clip = win.clipboard_get()
                    except Exception:  # noqa: BLE001 - буфер пуст или недоступен
                        messagebox.showinfo(
                            "Буфер обмена пуст",
                            "Скопируйте ключ и нажмите «Вставить» ещё раз.", parent=win)
                        return
                    target.delete(0, "end")
                    target.insert(0, clip.strip())
                ctk.CTkButton(line, text="Вставить", width=90,
                              command=paste_here).pack(side="left", padx=(8, 0))
            fields[key] = entry

        row("Имя ученика", "student_name", current.student_name)
        row("Класс", "student_grade", current.student_grade)
        ctk.CTkLabel(win, text="Предмет, тема и дата определяются автоматически по занятию.",
                     font=ctk.CTkFont(size=11), text_color=MUTED, anchor="w").pack(
            fill="x", padx=24, pady=(10, 0))

        ctk.CTkLabel(win, text="Движок генерации", anchor="w").pack(fill="x", padx=24, pady=(10, 0))
        backend_menu = ctk.CTkOptionMenu(win, values=list(BACKEND_LABELS))
        reverse = {v: k for k, v in BACKEND_LABELS.items()}
        backend_menu.set(reverse.get(current.backend, next(iter(BACKEND_LABELS))))
        backend_menu.pack(fill="x", padx=24)
        fields["backend"] = backend_menu

        row("Модель Ollama", "ollama_model", current.ollama_model)
        row("Ключ DeepSeek (необязательно, только для облачного режима)",
            "deepseek_api_key", current.deepseek_api_key, paste=True)
        row("Ключ GigaChat (необязательно, Authorization key из кабинета Сбера)",
            "gigachat_auth_key", current.gigachat_auth_key, paste=True)
        row("Сертификат Минцифры для GigaChat (пусто = gigachat_root_ca.crt в папке программы)",
            "gigachat_ca_file", current.gigachat_ca_file, browse=True)
        insecure = ctk.CTkCheckBox(win, text="Не проверять сертификат GigaChat (менее безопасно)")
        if current.gigachat_insecure_tls:
            insecure.select()
        insecure.pack(anchor="w", padx=24, pady=(10, 0))
        fields["gigachat_insecure_tls"] = insecure

        def save() -> None:
            form = {key: widget.get() for key, widget in fields.items()}
            form["gigachat_insecure_tls"] = bool(insecure.get())
            form["generate_materials"] = True
            new_settings = settings_from_form(current, form)
            try:
                save_settings(new_settings)
            except OSError as exc:
                messagebox.showerror("Не удалось сохранить", str(exc), parent=win)
                return
            self.settings = new_settings
            self._refresh_student_label()
            self._log_now("Настройки сохранены.")
            win.destroy()

        ctk.CTkButton(win, text="Сохранить", height=44, fg_color=SUCCESS,
                      hover_color=SUCCESS_HOVER, command=save).pack(
            fill="x", padx=24, pady=(18, 8))
        ctk.CTkLabel(
            win, text="Всё работает локально. Облако (DeepSeek или GigaChat)\n"
                      "используется только если выбран этот движок и введён ключ.",
            font=ctk.CTkFont(size=11), text_color=MUTED,
        ).pack(pady=(4, 0))

    def open_folder(self) -> None:
        open_in_explorer(output_dir())

    # ------------------------------------------------------------------ #
    #  Циклы обновления
    # ------------------------------------------------------------------ #
    def _tick(self) -> None:
        if self._closing:
            return
        controller = self.controller
        try:
            if controller is not None and controller.is_recording:
                self.timer_label.configure(text=format_hms(controller.elapsed))
        except Exception:  # noqa: BLE001
            pass
        self.after(250, self._tick)

    def _poll_events(self) -> None:
        if self._closing:
            return
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            try:
                self._handle_event(kind, payload)
            except Exception:  # noqa: BLE001 - одно событие не должно рушить окно
                log.error("Ошибка обработки события «%s»:\n%s", kind,
                          traceback.format_exc())
        self.after(150, self._poll_events)

    def _handle_event(self, kind: str, payload) -> None:
        if kind == "log":
            self._log_now(str(payload))
        elif kind == "processing":
            self._set_state("processing")
            self._set_status("⏳  Обработка: распознаю запись…", ACCENT)
        elif kind == "status":
            self._set_status("⏳  " + str(payload), ACCENT)
        elif kind == "progress":
            progress: Progress = payload
            self._set_status("⏳  " + (progress.message or "Распознаю…"), ACCENT)
        elif kind == "transcript":
            path = Path(payload)
            self._failed = False
            self.last_transcript = path
            self._log_now(f"Расшифровка сохранена: {path}")
        elif kind == "materials":
            files: GeneratedFiles = payload
            self.last_notes = files.notes_path
            self.last_report = files.report_path
            self.notes_button.configure(state="normal")
            self.report_button.configure(state="normal")
            for warning in files.warnings:
                self._log_now("Внимание: " + warning)
            fallback = [w for w in files.warnings if "шаблон" in w or "недоступна" in w]
            if fallback:
                messagebox.showwarning(
                    "Материалы созданы по шаблону",
                    "Языковая модель не использована, файлы — черновики:\n\n"
                    + "\n".join(fallback), parent=self)
            self._log_now(f"Конспект: {files.notes_path.name}")
            self._log_now(f"Отчёт: {files.report_path.name}")
        elif kind == "materials_error":
            self._failed = True
            self._log_now(f"Материалы не созданы: {payload}")
            messagebox.showwarning("Материалы не созданы", str(payload), parent=self)
        elif kind == "error":
            self._failed = True
            self._set_status("✖  Не удалось расшифровать", DANGER)
            self._log_now(f"Ошибка: {payload}")
            wav_hint = ""
            if self.recording_result is not None:
                wav_hint = (
                    "\n\nАудиозапись сохранена, её можно расшифровать позже:\n"
                    f"{self.recording_result.wav_path}"
                )
            messagebox.showerror("Расшифровка не удалась", f"{payload}{wav_hint}", parent=self)
        elif kind == "finished":
            self._set_state("idle")
            self.timer_label.configure(text="00:00:00")
            if payload and not self._failed:
                self._set_status("✔  Готово — материалы можно скачать", SUCCESS)
                try:
                    self.bell()
                except Exception:  # noqa: BLE001
                    pass
            elif not payload:
                self._set_status("✖  Не удалось расшифровать — запись сохранена", DANGER)
            else:
                self._set_status("✔  Текст готов, материалы не созданы", "#E0A100")
        elif kind == "idle":
            self._set_state("idle")
            if not self._failed and self.last_notes is None:
                self._set_status("Готов к записи")
            self.timer_label.configure(text="00:00:00")

    # ------------------------------------------------------------------ #
    def _on_close(self) -> None:
        controller = self.controller
        if controller is not None and controller.is_recording:
            if not messagebox.askyesno(
                "Идёт запись",
                "Запись ещё идёт. Остановить её и закрыть программу?\n"
                "Текст и материалы не будут созданы.",
                parent=self,
            ):
                return
            try:
                controller.stop()
            except Exception:  # noqa: BLE001
                pass
        if self._busy and not messagebox.askyesno(
            "Идёт обработка",
            "Обработка ещё не закончена. Закрыть программу?",
            parent=self,
        ):
            return
        if self.transcriber is not None:
            self.transcriber.cancel()
        self._closing = True
        free_model()
        try:
            self.destroy()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------- #
#  Вспомогательные функции
# --------------------------------------------------------------------------- #
def apply_window_icon(window) -> None:
    """Ставит иконку окна из папки assets (если файл на месте)."""
    assets = Path(__file__).resolve().parents[1] / "assets"
    ico, png = assets / "icon.ico", assets / "icon.png"
    try:
        if sys.platform == "win32" and ico.exists():
            window.iconbitmap(str(ico))
            return
        if png.exists():
            from PIL import Image, ImageTk

            with Image.open(png) as opened:
                image = ImageTk.PhotoImage(opened)
            window.iconphoto(True, image)
            window._tutor_icon = image  # держим ссылку, иначе иконка исчезнет
    except Exception as exc:  # noqa: BLE001 - иконка не критична
        log.debug("Не удалось поставить иконку окна: %s", exc)


def open_in_explorer(path: Path) -> None:
    """Открывает папку и выделяет файл в проводнике."""
    try:
        if sys.platform == "win32":
            if path.is_file():
                subprocess.Popen(["explorer", "/select,", str(path)])
            else:
                os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path if path.is_dir() else path.parent)])
    except Exception as exc:  # noqa: BLE001
        log.warning("Не удалось открыть %s: %s", path, exc)


def run() -> None:
    """Запускает окно (используется из main.py и тестов)."""
    App().mainloop()
