# gui.py (v12.7 PRO)
# Edge TTS: выбор голоса (ярлык↔ShortName), скорость/тон/пауза; TTS-гейн
# Переключатель «Редактировать текст после перевода»
# Встроенный полноэкранный редактор SRT (единый текст, удобно копировать/вставлять целиком)
from __future__ import annotations

import os
import re
import sys
import inspect
import subprocess
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from typing import Optional, Callable

import requests
import ttkbootstrap as ttk
from tkinter import filedialog, messagebox
from ttkbootstrap.scrolled import ScrolledText

import config as CFG
from config import LMSTUDIO_API, SILERO_VOICES_V4, FFMPEG_PATH
from pipeline import run_batch_pipeline


__all__ = ["VideoTranslatorGUI"]


# ============================ helpers ============================

def _parse_edge_rate(rate_str: str) -> int:
    """
    '+20%' -> 20,  '-5%' -> -5,  '0%' -> 0
    Любой мусор -> 0
    """
    m = re.match(r'^\s*([+\-]?\d{1,3})\s*%\s*$', str(rate_str or ''))
    try:
        v = int(m.group(1)) if m else 0
    except Exception:
        v = 0
    return max(-50, min(50, v))


def _parse_edge_pitch(pitch_str: str) -> int:
    """
    '+80Hz' -> 80, '-120Hz' -> -120, '0Hz' -> 0
    Любой мусор -> 0
    """
    m = re.match(r'^\s*([+\-]?\d{1,4})\s*Hz\s*$', str(pitch_str or ''), flags=re.I)
    try:
        v = int(m.group(1)) if m else 0
    except Exception:
        v = 0
    return max(-300, min(300, v))


def _safe_int(v, lo, hi, default):
    try:
        n = int(v)
    except Exception:
        n = default
    return max(lo, min(hi, n))


def _atomic_write_text(target_path: str, text: str, encoding: str = "utf-8") -> None:
    """
    Безопасная атомарная запись:
    1) пишем во временный файл в той же папке
    2) flush + fsync
    3) os.replace -> мгновенная подмена целевого файла
    """
    folder = os.path.dirname(target_path) or "."
    os.makedirs(folder, exist_ok=True)
    tmp_fd = None
    tmp_path = None
    try:
        tmp_fd, tmp_path = tempfile.mkstemp(prefix=".srt_tmp_", suffix=".tmp", dir=folder, text=True)
        with os.fdopen(tmp_fd, "w", encoding=encoding, newline="") as f:
            tmp_fd = None  # управление дескриптором забирает файловый объект
            if not text.endswith("\n"):
                text = text + "\n"
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        # атомарная замена
        os.replace(tmp_path, target_path)
    finally:
        # если вдруг не дошли до replace — подчистим
        if tmp_fd is not None:
            try:
                os.close(tmp_fd)
            except Exception:
                pass
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


# ============================ GUI ============================

class VideoTranslatorGUI(ttk.Window):
    def __init__(self):
        super().__init__(themename="darkly")
        self.title("Конвейер перевода видео v12.7 PRO")
        self.geometry("1120x960")
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.should_stop_flag = threading.Event()
        self.processing_thread: Optional[threading.Thread] = None

        # Edge-голоса: label -> short (ShortName)
        self._edge_label_to_short: dict[str, str] = {}
        self._edge_short_to_label: dict[str, str] = {}

        # значения по умолчанию из config
        self._edge_rate_default = _parse_edge_rate(getattr(CFG, "EDGE_TTS_RATE", "0%"))
        self._edge_pitch_default = _parse_edge_pitch(getattr(CFG, "EDGE_TTS_PITCH", "0Hz"))
        self._edge_pause_default = int(getattr(CFG, "EDGE_TTS_SENTENCE_PAUSE_MS", 60))
        self._tts_gain_db_default = float(getattr(CFG, "TTS_GAIN_DB", 0.5))

        # --- состояние ПОЛНОГО редактора SRT ---
        self._full_editor_toplevel: tk.Toplevel | None = None
        self._full_editor_event: threading.Event | None = None     # блокирует пайплайн до подтверждения
        self._full_editor_text: ScrolledText | None = None         # сам текстовый виджет (ScrolledText)
        self._full_editor_dirty: bool = False                      # флаг несохранённых правок
        self._full_editor_path: str | None = None                  # путь к редактируемому SRT
        self._full_editor_initial: str = ""                        # исходный текст (для отката)

        self.setup_gui()
        # не блокируем UI — загружаем голоса Edge асинхронно
        self._prefetch_edge_voices_async()

    # ---------- UI BUILD ----------

    def _update_volume_label(self, value):
        try:
            percent_value = f"{float(value):.0f}%"
        except Exception:
            percent_value = "0%"
        self.volume_label_var.set(percent_value)

    def setup_gui(self):
        main_padding = {"padx": 10, "pady": 5}

        # 1. источник
        source_frame = ttk.LabelFrame(self, text=" 1. Выберите источник (файл или папку) ", padding=10)
        source_frame.pack(fill="x", **main_padding)
        source_frame.columnconfigure(1, weight=1)

        self.source_path_entry = ttk.Entry(source_frame, font=("Helvetica", 10))
        self.source_path_entry.grid(row=0, column=1, columnspan=2, sticky="ew", padx=(0, 5))

        ttk.Button(
            source_frame, text="Выбрать файл...", command=self.browse_file, bootstyle="info-outline"
        ).grid(row=1, column=1, sticky="e", pady=(5, 0))

        ttk.Button(
            source_frame, text="Выбрать папку...", command=self.browse_folder, bootstyle="info-outline"
        ).grid(row=1, column=2, sticky="w", pady=(5, 0), padx=5)

        # 2. папка назначения
        dest_frame = ttk.LabelFrame(self, text=" 2. Укажите папку для сохранения ", padding=10)
        dest_frame.pack(fill="x", **main_padding)
        dest_frame.columnconfigure(1, weight=1)

        self.dest_path_entry = ttk.Entry(dest_frame, font=("Helvetica", 10))
        self.dest_path_entry.grid(row=0, column=1, sticky="ew", padx=(0, 5))

        ttk.Button(
            dest_frame, text="Обзор...", command=self.browse_dest_folder, bootstyle="info-outline"
        ).grid(row=0, column=2)

        # 3. настройки
        settings_frame = ttk.LabelFrame(self, text=" 3. Настройки процесса ", padding=10)
        settings_frame.pack(fill="x", **main_padding)

        # левая колонка
        left_col = ttk.Frame(settings_frame)
        left_col.pack(side="left", fill="y", padx=(0, 20), anchor="n")

        ttk.Label(left_col, text="Модель Whisper:").grid(row=0, column=0, sticky="w", pady=(0, 5))
        self.whisper_model_var = tk.StringVar(value="medium")
        ttk.Combobox(
            left_col,
            textvariable=self.whisper_model_var,
            values=["tiny", "base", "small", "medium", "large-v3"],
            width=20, state="readonly"
        ).grid(row=0, column=1, padx=5, pady=(0, 5))

        # выбор движка TTS
        ttk.Label(left_col, text="Движок TTS:").grid(row=1, column=0, sticky="w", pady=(10, 5))
        self.tts_engine_var = tk.StringVar(value="Edge (Microsoft Neural)")
        engine_cb = ttk.Combobox(
            left_col,
            textvariable=self.tts_engine_var,
            values=["Edge (Microsoft Neural)", "Silero (быстрый)", "XTTS (эмоциональный)"],
            width=22, state="readonly"
        )
        engine_cb.grid(row=2, column=0, columnspan=2, sticky="w")
        engine_cb.bind("<<ComboboxSelected>>", self.toggle_tts_settings)

        # параметры Silero
        self.silero_settings_frame = ttk.Frame(left_col)
        self.silero_settings_frame.grid(row=3, column=0, columnspan=2, sticky="w", pady=(10, 0))
        ttk.Label(self.silero_settings_frame, text="Голос Silero (v4):").grid(row=0, column=0, sticky="w")
        self.silero_speaker_var = tk.StringVar(value=SILERO_VOICES_V4[0] if SILERO_VOICES_V4 else "aidar_v4")
        ttk.Combobox(
            self.silero_settings_frame,
            textvariable=self.silero_speaker_var,
            values=SILERO_VOICES_V4 or ["aidar_v4"], width=12, state="readonly"
        ).grid(row=0, column=1, padx=5)

        # параметры XTTS
        self.xtts_settings_frame = ttk.Frame(left_col)
        ttk.Label(self.xtts_settings_frame, text="Аудио-образец (3–15 сек):").grid(row=0, column=0, sticky="w")
        self.xtts_ref_entry = ttk.Entry(self.xtts_settings_frame, font=("Helvetica", 9))
        self.xtts_ref_entry.grid(row=1, column=0, sticky="ew", padx=(0, 6), pady=(5, 0))
        self.xtts_settings_frame.columnconfigure(0, weight=1)
        ttk.Button(
            self.xtts_settings_frame, text="...", command=self.browse_ref_audio,
            bootstyle="info-outline", width=4
        ).grid(row=1, column=1, padx=(0, 0), pady=(5, 0))

        # параметры Edge (Microsoft Neural)
        self.edge_settings_frame = ttk.Frame(left_col)

        ttk.Label(self.edge_settings_frame, text="Голос Edge TTS:").grid(row=0, column=0, sticky="w")
        # показываем ЧЕЛОВЕЧЕСКИЙ ЛЕЙБЛ; храним ShortName в мапе
        self.edge_voice_label_var = tk.StringVar(value="…загрузка…")
        self.edge_voice_cb = ttk.Combobox(
            self.edge_settings_frame,
            textvariable=self.edge_voice_label_var,
            values=["…загрузка…"],
            width=36, state="readonly"
        )
        self.edge_voice_cb.grid(row=0, column=1, padx=5, sticky="w")

        ttk.Button(
            self.edge_settings_frame, text="Обновить список",
            command=self._prefetch_edge_voices_async, bootstyle="secondary-outline"
        ).grid(row=0, column=2, padx=(6, 0))

        ttk.Label(self.edge_settings_frame, text="Скорость (%):").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.edge_rate_var = tk.IntVar(value=self._edge_rate_default)
        ttk.Spinbox(
            self.edge_settings_frame, from_=-50, to=50, increment=1,
            textvariable=self.edge_rate_var, width=8
        ).grid(row=1, column=1, sticky="w", pady=(8, 0))

        ttk.Label(self.edge_settings_frame, text="Тон (Hz):").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.edge_pitch_var = tk.IntVar(value=self._edge_pitch_default)
        ttk.Spinbox(
            self.edge_settings_frame, from_=-300, to=300, increment=10,
            textvariable=self.edge_pitch_var, width=8
        ).grid(row=2, column=1, sticky="w", pady=(6, 0))

        ttk.Label(self.edge_settings_frame, text="Пауза между фразами (мс):").grid(row=3, column=0, sticky="w", pady=(6, 0))
        self.edge_pause_var = tk.IntVar(value=self._edge_pause_default)
        ttk.Spinbox(
            self.edge_settings_frame, from_=0, to=1000, increment=20,
            textvariable=self.edge_pause_var, width=8
        ).grid(row=3, column=1, sticky="w", pady=(6, 0))

        # правая колонка
        right_col = ttk.Frame(settings_frame)
        right_col.pack(side="left", fill="y", padx=(10, 0), anchor="n")

        # громкость новой TTS-дорожки (дБ)
        ttk.Label(right_col, text="Громкость новой дорожки (дБ):").pack(anchor="w", pady=(0, 4))
        self.tts_gain_db_var = tk.DoubleVar(value=self._tts_gain_db_default)
        ttk.Spinbox(
            right_col, from_=-12.0, to=+12.0, increment=0.5,
            textvariable=self.tts_gain_db_var, width=8
        ).pack(anchor="w")

        # оставлять оригинал на фоне
        self.mix_audio_var = tk.BooleanVar(value=False)
        self.mix_audio_checkbox = ttk.Checkbutton(
            right_col, text="Оставить тихий оригинал на фоне",
            variable=self.mix_audio_var, bootstyle="square-toggle"
        )
        self.mix_audio_checkbox.pack(anchor="w", pady=(12, 5))

        ttk.Label(right_col, text="Громкость оригинала:").pack(anchor="w", pady=(5, 0))
        slider_frame = ttk.Frame(right_col)
        slider_frame.pack(fill="x", expand=True)
        self.original_volume_var = tk.IntVar(value=20)
        self.volume_slider = ttk.Scale(
            slider_frame, from_=0, to=100, variable=self.original_volume_var,
            orient="horizontal", command=self._update_volume_label
        )
        self.volume_slider.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.volume_label_var = tk.StringVar()
        self.volume_label = ttk.Label(slider_frame, textvariable=self.volume_label_var, width=5)
        self.volume_label.pack(side="left")
        self._update_volume_label(self.original_volume_var.get())

        # подсказка по процентам → восприятию
        ttk.Label(
            right_col,
            text="Подсказка: 0–20% — тихий фон; 30–40% — уже заметно.",
            bootstyle="secondary"
        ).pack(anchor="w", pady=(6, 0))

        self.cleanup_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            right_col, text="Удалять временные файлы",
            variable=self.cleanup_var, bootstyle="square-toggle"
        ).pack(anchor="w", pady=(10, 0))

        # === Переключатель «Редактировать текст после перевода» ===
        self.pause_for_edit_var = tk.BooleanVar(value=False)
        try:
            # если доступен красивый Switch
            switch = ttk.Switch(
                right_col,
                text="Редактировать текст после перевода",
                variable=self.pause_for_edit_var,
                bootstyle="success"
            )
        except Exception:
            # фолбэк — чекбокс
            switch = ttk.Checkbutton(
                right_col,
                text="Редактировать текст после перевода",
                variable=self.pause_for_edit_var,
                bootstyle="square-toggle"
            )
        switch.pack(anchor="w", pady=(10, 0))

        # показать корректный блок настроек при старте
        self.toggle_tts_settings()

        # 4. управление
        action_frame = ttk.LabelFrame(self, text=" 4. Управление ", padding=10)
        action_frame.pack(fill="x", **main_padding)
        self.start_button = ttk.Button(action_frame, text="Старт",
                                       command=self.run_batch_thread, bootstyle="success")
        self.start_button.pack(side="left", padx=(0, 5))
        self.stop_button = ttk.Button(action_frame, text="Стоп",
                                      command=self.stop_pipeline, bootstyle="danger", state='disabled')
        self.stop_button.pack(side="left", padx=5)
        self.copy_log_button = ttk.Button(action_frame, text="Скопировать лог",
                                          command=self.copy_log, bootstyle="secondary")
        self.copy_log_button.pack(side="left", padx=5)

        self.progress = ttk.Progressbar(self, mode="determinate", bootstyle="success-striped")
        self.progress.pack(fill="x", padx=10, pady=10)

        log_frame = ttk.LabelFrame(self, text=" Лог процесса ", padding=10)
        log_frame.pack(fill="both", expand=True, **main_padding)
        self.log_text = ScrolledText(log_frame, wrap="word", autohide=True, font=("Courier New", 9))
        self.log_text.text.configure(state='disabled')
        self.log_text.pack(side="left", fill="both", expand=True)

    # ---------- Edge voices fetch ----------

    def _prefetch_edge_voices_async(self):
        """Асинхронно загружаем список голосов Edge (ru) и обновляем комбобокс."""
        def worker():
            try:
                from tts_edge import edge_voice_choices, refresh_voices
                # освежим кэш (если офлайн — сработает локальный фолбэк)
                refresh_voices(force=True)

                # предпочтем точный ru-RU; если пусто — любой 'ru'; если пусто — любые нейронные
                choices = edge_voice_choices(locale="ru-RU")
                if not choices:
                    choices = edge_voice_choices(lang_prefix="ru")
                if not choices:
                    choices = edge_voice_choices(lang_prefix=None)

                # построим мапы
                label_to_short = {}
                short_to_label = {}
                for short, label in choices:
                    label_to_short[label] = short
                    short_to_label[short] = label

                # Человекочитаемый лейбл текущего CFG.EDGE_TTS_VOICE
                cur_short = (getattr(CFG, "EDGE_TTS_VOICE", "") or "").strip()
                cur_label = short_to_label.get(cur_short)

                if not cur_label and choices:
                    # если текущий ShortName не найден — выберем первый
                    cur_short = choices[0][0]
                    cur_label = choices[0][1]

                def _apply():
                    self._edge_label_to_short = label_to_short
                    self._edge_short_to_label = short_to_label
                    labels = list(label_to_short.keys()) or ["(голоса не найдены)"]
                    self.edge_voice_cb.configure(values=labels)
                    if cur_label:
                        self.edge_voice_label_var.set(cur_label)
                    else:
                        self.edge_voice_label_var.set(labels[0])
                self.after(0, _apply)

            except Exception as e:
                self.log_print(f"[EdgeTTS] Не удалось получить список голосов: {e}")

        threading.Thread(target=worker, daemon=True).start()

    def _get_selected_edge_short(self) -> str:
        """Вернуть выбранный ShortName из комбобокса (через label→short)."""
        label = (self.edge_voice_label_var.get() or "").strip()
        short = self._edge_label_to_short.get(label)
        if short:
            return short
        # фолбэк — оставим то, что было в конфиге
        return (getattr(CFG, "EDGE_TTS_VOICE", "") or "").strip() or "ru-RU-SvetlanaNeural"

    # ---------- pipeline ----------

    def run_batch_thread(self):
        source_path = self.source_path_entry.get()
        dest_path = self.dest_path_entry.get()

        if not (source_path and os.path.exists(source_path)):
            messagebox.showerror("Ошибка", "Выберите исходный файл или папку!")
            return

        if not dest_path:
            if os.path.isfile(source_path):
                dest_path = os.path.dirname(source_path)
            else:
                dest_path = source_path
            self.dest_path_entry.delete(0, tk.END)
            self.dest_path_entry.insert(0, dest_path)
            if not messagebox.askyesno(
                "Подтверждение",
                f"Папка для сохранения не указана. Результаты будут сохранены в:\n\n{dest_path}\n\nПродолжить?"
            ):
                return

        if not os.path.isdir(dest_path):
            messagebox.showerror("Ошибка", f"Папка для сохранения не существует:\n{dest_path}")
            return

        # доступность LM Studio
        try:
            requests.get(LMSTUDIO_API.replace("/v1/chat/completions", "/v1/models"), timeout=3)
        except requests.exceptions.RequestException:
            messagebox.showerror("Ошибка", "Нет подключения к LM Studio. Убедитесь, что сервер запущен.")
            return

        # движок TTS → конфиг
        engine_choice = self.tts_engine_var.get()
        if engine_choice.startswith("Silero"):
            CFG.TTS_BACKEND = "silero"
        elif engine_choice.startswith("XTTS"):
            CFG.TTS_BACKEND = "xtts"
        else:
            CFG.TTS_BACKEND = "edge"

        # применим настройки Edge в конфиг (если выбран Edge)
        if CFG.TTS_BACKEND == "edge":
            try:
                CFG.EDGE_TTS_VOICE = self._get_selected_edge_short()
            except Exception:
                pass
            # скорость/тон/пауза
            rate_val = _safe_int(self.edge_rate_var.get(), -50, 50, 0)
            pitch_val = _safe_int(self.edge_pitch_var.get(), -300, 300, 0)
            pause_ms = _safe_int(self.edge_pause_var.get(), 0, 1000, 60)
            CFG.EDGE_TTS_RATE = f"{rate_val:+d}%"
            CFG.EDGE_TTS_PITCH = f"{pitch_val:+d}Hz"
            CFG.EDGE_TTS_SENTENCE_PAUSE_MS = pause_ms

        # применим гейн TTS (дБ) в конфиг
        try:
            CFG.TTS_GAIN_DB = float(self.tts_gain_db_var.get())
        except Exception:
            CFG.TTS_GAIN_DB = self._tts_gain_db_default

        # XTTS: проверка эталона
        if CFG.TTS_BACKEND == "xtts":
            ref = self.xtts_ref_entry.get()
            if not os.path.isfile(ref):
                messagebox.showerror("Ошибка", "Для XTTS необходимо выбрать аудио-образец!")
                return

        # подготовка UI
        self.should_stop_flag.clear()
        self.start_button.config(state='disabled')
        self.stop_button.config(state='normal')
        self.log_text.text.configure(state='normal')
        self.log_text.delete('1.0', tk.END)
        self.log_text.text.configure(state='disabled')

        # *** Запускаем пайплайн через обёртку, которая ПО ВОЗМОЖНОСТИ передаст колбэк редактирования ***
        use_edit = bool(self.pause_for_edit_var.get())

        # базовые аргументы согласно текущей сигнатуре run_batch_pipeline
        base_args = (
            source_path, dest_path, self.whisper_model_var.get(),
            self.log_print, self.update_progress, self.should_stop_flag,
            self.on_pipeline_finish, self.mix_audio_var.get(),
            self.original_volume_var.get(), self.cleanup_var.get(),
            self.tts_engine_var.get(), self.silero_speaker_var.get(),
            self.xtts_ref_entry.get(),
            self.update_download_progress,
        )

        self.processing_thread = threading.Thread(
            target=self._pipeline_entry,
            args=(use_edit, base_args),
            daemon=True
        )
        self.processing_thread.start()

    def _pipeline_entry(self, use_edit: bool, base_args: tuple):
        """
        Обёртка над run_batch_pipeline:
        - Если включено «Редактировать», ПЫТАЕМСЯ передать дополнительный колбэк wait_user_edit_blocking.
          Если текущая версия pipeline не поддерживает этот параметр — тихо вызываем без него.
        - Если переключатель выключен — обычный вызов.
        """
        try:
            sig = inspect.signature(run_batch_pipeline)
            params = list(sig.parameters.keys())
            candidate_names = {
                "edit_callback", "on_edit", "on_srt_ready",
                "wait_user_edit_callback", "pause_for_edit_callback"
            }
            name_to_use = None
            for n in params:
                if n in candidate_names:
                    name_to_use = n
                    break

            if use_edit:
                if name_to_use:
                    kwargs = {name_to_use: self.wait_user_edit_blocking}
                    run_batch_pipeline(*base_args, **kwargs)
                else:
                    # Возможно, последний позиционный параметр — именно наш колбэк
                    try:
                        run_batch_pipeline(*((*base_args,) + (self.wait_user_edit_blocking,)))
                    except TypeError:
                        self.log_print("[UI] Текущая версия pipeline не поддерживает колбэк редактирования. Продолжаю без редактора.")
                        run_batch_pipeline(*base_args)
            else:
                run_batch_pipeline(*base_args)

        except Exception as e:
            self.on_pipeline_finish(is_success=False, message=str(e), title="Ошибка запуска пайплайна")

    def update_download_progress(self, text: str):
        if text:
            self.log_print(f"[DOWNLOAD] {text}")

    def toggle_tts_settings(self, event=None):
        choice = self.tts_engine_var.get()
        # скрыть всё
        self.silero_settings_frame.grid_remove()
        self.xtts_settings_frame.grid_remove()
        self.edge_settings_frame.grid_remove()

        if choice.startswith("Silero"):
            self.silero_settings_frame.grid(row=3, column=0, columnspan=2, sticky="w", pady=(10, 0))
        elif choice.startswith("XTTS"):
            self.xtts_settings_frame.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        else:
            self.edge_settings_frame.grid(row=3, column=0, columnspan=2, sticky="w", pady=(10, 0))

    def browse_ref_audio(self):
        path = filedialog.askopenfilename(
            title="Выберите аудио-образец (WAV/MP3)",
            filetypes=[('Аудио', '*.wav;*.mp3')]
        )
        if path:
            self.xtts_ref_entry.delete(0, tk.END)
            self.xtts_ref_entry.insert(0, path)

    def browse_file(self):
        path = filedialog.askopenfilename(
            title="Выберите видеофайл",
            filetypes=[('Видео', '*.mp4;*.mkv;*.avi;*.mov;*.webm')]
        )
        if path:
            self.source_path_entry.delete(0, tk.END)
            self.source_path_entry.insert(0, path)
            if not self.dest_path_entry.get():
                self.dest_path_entry.insert(0, os.path.dirname(path))

    def browse_folder(self):
        path = filedialog.askdirectory(title="Выберите папку с видео")
        if path:
            self.source_path_entry.delete(0, tk.END)
            self.source_path_entry.insert(0, path)
            if not self.dest_path_entry.get():
                self.dest_path_entry.insert(0, path)

    def browse_dest_folder(self):
        path = filedialog.askdirectory(title="Выберите папку для сохранения результатов")
        if path:
            self.dest_path_entry.delete(0, tk.END)
            self.dest_path_entry.insert(0, path)

    def stop_pipeline(self):
        self.log_print('\n[СТОП] Отправлен сигнал остановки... Дождитесь завершения текущей операции.')
        self.should_stop_flag.set()
        self.stop_button.config(state='disabled')

    def log_print(self, msg: str):
        if self.winfo_exists():
            self.after(0, self._log_update, msg)

    def _log_update(self, msg: str):
        self.log_text.text.configure(state='normal')
        self.log_text.insert(tk.END, msg + '\n')
        self.log_text.see(tk.END)
        self.log_text.text.configure(state='disabled')

    def update_progress(self, value: int):
        if self.winfo_exists():
            self.progress['value'] = value

    def copy_log(self):
        log_content = self.log_text.get("1.0", tk.END).strip()
        if log_content:
            self.clipboard_clear()
            self.clipboard_append(log_content)
            self.log_print("\n--- Лог скопирован в буфер обмена ---\n")

    def on_pipeline_finish(self, is_success=False, message="", title="", is_cleanup_call=False):
        self.after(0, self._on_pipeline_finish_ui, is_success, message, title, is_cleanup_call)

    def _on_pipeline_finish_ui(self, is_success, message, title, is_cleanup_call):
        if is_cleanup_call:
            if self.should_stop_flag.is_set():
                self.log_print("\n[СТОП] Операция отменена пользователем.")
            self.progress["value"] = 0
            self.start_button.config(state="normal")
            self.stop_button.config(state="disabled")
            return

        if message and title:
            if is_success:
                messagebox.showinfo(title, message)
            else:
                if not self.should_stop_flag.is_set():
                    messagebox.showerror(title, message)

    def on_closing(self):
        if self.processing_thread and self.processing_thread.is_alive():
            if messagebox.askyesno("Подтверждение", "Процесс ещё выполняется. Выйти?"):
                self.should_stop_flag.set()
                self.destroy()
        else:
            self.destroy()

    # ============================ ПОЛНЫЙ редактор SRT (единый текст, блокирующий) ============================

    def wait_user_edit_blocking(self, srt_path: str):
        """
        Вызывается из рабочего потока пайплайна.
        Создаёт окно ПОЛНОГО редактора SRT (единый текст), блокирует поток до «Продолжить».
        """
        ev = threading.Event()
        self._full_editor_event = ev
        self._full_editor_path = srt_path

        def _open_editor():
            # если уже открыто — сфокусироваться
            if self._full_editor_toplevel and self._full_editor_toplevel.winfo_exists():
                self._full_editor_toplevel.lift()
                self._full_editor_toplevel.focus_force()
                return

            top = ttk.Toplevel(self)
            top.title("Редактирование перевода (SRT) — полный текст")
            top.geometry("1040x680")
            self._full_editor_toplevel = top

            # верхняя панель действий
            toolbar = ttk.Frame(top)
            toolbar.pack(side="top", fill="x", padx=10, pady=(10, 6))

            ttk.Button(toolbar, text="Сохранить (Ctrl+S)", bootstyle="info", command=self._full_editor_save)\
                .pack(side="left")
            ttk.Button(toolbar, text="Откатить к исходному", bootstyle="secondary", command=self._full_editor_revert)\
                .pack(side="left", padx=6)
            ttk.Button(toolbar, text="Перезагрузить с диска", bootstyle="secondary", command=self._full_editor_reload)\
                .pack(side="left")
            ttk.Button(toolbar, text="Копировать всё", bootstyle="secondary", command=self._full_editor_copy_all)\
                .pack(side="left", padx=(12, 0))
            ttk.Button(toolbar, text="Заменить содержимое из буфера", bootstyle="warning",
                       command=self._full_editor_replace_with_clipboard).pack(side="left", padx=6)
            ttk.Button(toolbar, text="Продолжить", bootstyle="success", command=self._full_editor_continue)\
                .pack(side="right")

            # сам редактор
            editor_wrap = ttk.Frame(top)
            editor_wrap.pack(side="top", fill="both", expand=True, padx=10, pady=(0, 10))
            self._full_editor_text = ScrolledText(editor_wrap, autohide=True, font=("Consolas", 12), wrap="word")
            self._full_editor_text.pack(fill="both", expand=True)

            # контекстное меню для быстрых операций
            ctx = tk.Menu(self._full_editor_text, tearoff=0)
            ctx.add_command(label="Копировать", command=self._full_editor_copy_selection)
            ctx.add_command(label="Вырезать", command=self._full_editor_cut_selection)
            ctx.add_command(label="Вставить", command=self._full_editor_paste)
            ctx.add_separator()
            ctx.add_command(label="Выделить всё", command=self._full_editor_select_all)
            self._full_editor_text.text.bind("<Button-3>", lambda e: (ctx.tk_popup(e.x_root, e.y_root)))

            # хоткеи
            self._full_editor_text.text.bind("<Control-s>", lambda e: (self._full_editor_save(), "break"))
            self._full_editor_text.text.bind("<Control-a>", lambda e: (self._full_editor_select_all(), "break"))

            # Дополнительно к <<Modified>> пометим "грязь" на ввод/вставку/удаление
            self._full_editor_text.text.bind("<Key>", lambda e: self._mark_dirty())
            self._full_editor_text.text.bind("<<Paste>>", lambda e: self._mark_dirty())
            self._full_editor_text.text.bind("<<Cut>>", lambda e: self._mark_dirty())
            self._full_editor_text.text.bind("<<Modified>>", self._full_editor_on_modified)

            # загрузка текста
            try:
                with open(srt_path, "r", encoding="utf-8", errors="ignore") as f:
                    txt = f.read()
            except Exception as e:
                txt = ""
                self.log_print(f"[SRT] Ошибка чтения: {e}")

            self._full_editor_initial = txt
            self._full_editor_dirty = False
            self._full_editor_text.text.delete("1.0", "end")
            self._full_editor_text.text.insert("1.0", txt)
            try:
                # сброс системного флага модификации у tk.Text
                self._full_editor_text.text.edit_modified(False)
            except Exception:
                pass
            self._update_title_dirty()

            # закрытие окна (крестик)
            def _on_close():
                if self._full_editor_dirty:
                    res = messagebox.askyesno("Несохранённые изменения", "Сохранить изменения перед закрытием?")
                    if res:
                        if not self._full_editor_save():
                            return  # если сохр. не удалось — не закрываем
                top.destroy()
                if self._full_editor_event and not self._full_editor_event.is_set():
                    self._full_editor_event.set()

            top.protocol("WM_DELETE_WINDOW", _on_close)

        self.after(0, _open_editor)
        ev.wait()  # блокируем рабочий поток до «Продолжить»

    # ---------- обработчики ПОЛНОГО редактора ----------

    def _mark_dirty(self):
        self._full_editor_dirty = True
        self._update_title_dirty()

    def _update_title_dirty(self):
        if not (self._full_editor_toplevel and self._full_editor_toplevel.winfo_exists()):
            return
        base = "Редактирование перевода (SRT) — полный текст"
        mark = " *" if self._full_editor_dirty else ""
        self._full_editor_toplevel.title(base + mark)

    def _full_editor_on_modified(self, _evt=None):
        # Событие <<Modified>> срабатывает очень часто — сбрасываем флаг у виджета,
        # а наш флаг выставляем по факту
        try:
            self._full_editor_text.text.edit_modified(False)
        except Exception:
            pass
        self._mark_dirty()

    def _full_editor_select_all(self):
        try:
            self._full_editor_text.text.tag_add("sel", "1.0", "end-1c")
        except Exception:
            pass

    def _full_editor_copy_selection(self):
        try:
            txt = self._full_editor_text.text.get("sel.first", "sel.last")
        except tk.TclError:
            txt = self._full_editor_text.text.get("1.0", "end-1c")
        self.clipboard_clear()
        self.clipboard_append(txt)

    def _full_editor_cut_selection(self):
        try:
            txt = self._full_editor_text.text.get("sel.first", "sel.last")
            self._full_editor_text.text.delete("sel.first", "sel.last")
        except tk.TclError:
            return
        self.clipboard_clear()
        self.clipboard_append(txt)
        self._mark_dirty()

    def _full_editor_paste(self):
        try:
            data = self.clipboard_get()
            self._full_editor_text.text.insert("insert", data)
            self._mark_dirty()
        except tk.TclError:
            pass

    def _full_editor_copy_all(self):
        txt = self._full_editor_text.text.get("1.0", "end-1c")
        self.clipboard_clear()
        self.clipboard_append(txt)
        self.log_print("[SRT] Текст целиком скопирован в буфер.")

    def _full_editor_replace_with_clipboard(self):
        try:
            data = self.clipboard_get()
        except tk.TclError:
            messagebox.showwarning("Буфер обмена", "В буфере обмена нет текста.")
            return
        self._full_editor_text.text.delete("1.0", "end")
        self._full_editor_text.text.insert("1.0", data)
        self._mark_dirty()

    def _full_editor_revert(self):
        if self._full_editor_dirty:
            if not messagebox.askyesno("Откат", "Отменить несохранённые изменения и вернуть исходный текст?"):
                return
        self._full_editor_text.text.delete("1.0", "end")
        self._full_editor_text.text.insert("1.0", self._full_editor_initial)
        self._full_editor_dirty = False
        try:
            self._full_editor_text.text.edit_modified(False)
        except Exception:
            pass
        self._update_title_dirty()

    def _full_editor_reload(self):
        path = self._full_editor_path
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            self._full_editor_text.text.delete("1.0", "end")
            self._full_editor_text.text.insert("1.0", txt)
            self._full_editor_initial = txt
            self._full_editor_dirty = False
            try:
                self._full_editor_text.text.edit_modified(False)
            except Exception:
                pass
            self._update_title_dirty()
            self.log_print("[SRT] Перезагружено с диска.")
        except Exception as e:
            messagebox.showerror("Ошибка чтения", str(e))

    def _full_editor_save(self) -> bool:
        path = self._full_editor_path
        if not path:
            messagebox.showerror("Ошибка", "Неизвестен путь до SRT.")
            return False
        try:
            txt = self._full_editor_text.text.get("1.0", "end-1c")
            _atomic_write_text(path, txt, encoding="utf-8")
            # верификация записи (по возможности)
            try:
                with open(path, "r", encoding="utf-8", errors="strict") as f:
                    _ = f.read()  # просто проверка доступности
            except Exception:
                # повторная попытка записи обычным способом
                with open(path, "w", encoding="utf-8", newline="") as f:
                    if not txt.endswith("\n"):
                        txt = txt + "\n"
                    f.write(txt)

            self._full_editor_initial = txt
            self._full_editor_dirty = False
            try:
                self._full_editor_text.text.edit_modified(False)
            except Exception:
                pass
            self._update_title_dirty()
            self.log_print(f"[SRT] Сохранено: {path}")
            return True
        except Exception as e:
            messagebox.showerror("Ошибка сохранения", str(e))
            return False

    def _full_editor_continue(self):
        # Перед продолжением — предложим сохранить, если есть изменения
        if self._full_editor_dirty:
            res = messagebox.askyesno("Несохранённые изменения", "Сохранить изменения перед продолжением?")
            if res:
                if not self._full_editor_save():
                    return  # если не сохранилось — не уходим
            else:
                self.log_print("[SRT] Продолжаю без сохранения — изменения будут потеряны.")
        try:
            if self._full_editor_toplevel and self._full_editor_toplevel.winfo_exists():
                self._full_editor_toplevel.destroy()
        except Exception:
            pass
        if self._full_editor_event and not self._full_editor_event.is_set():
            self._full_editor_event.set()


# ============================ entrypoint (для одиночного запуска) ============================

if __name__ == '__main__':
    try:
        if not os.path.exists(FFMPEG_PATH):
            raise FileNotFoundError(f"FFmpeg не найден по пути: {FFMPEG_PATH}")

        os.environ['PATH'] = os.path.dirname(FFMPEG_PATH) + os.pathsep + os.environ.get('PATH', '')
        subprocess.run(
            [FFMPEG_PATH, '-version'],
            check=True,
            capture_output=True,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        )
        app = VideoTranslatorGUI()
        app.mainloop()
    except Exception as e:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "Критическая ошибка запуска",
            "Не удалось запустить приложение. Проверьте конфигурацию.\n\n"
            f"Системная ошибка: {e}"
        )
        root.destroy()
