# audio_cutter.py — простая утилита для вырезания аудиофрагмента из видео
from __future__ import annotations

import os
import re
import sys
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

# --- пробуем аккуратно импортировать ttkbootstrap ---
try:
    import ttkbootstrap as ttk
except ImportError:
    try:
        print("Установка ttkbootstrap...")
        subprocess.run([sys.executable, "-m", "pip", "install", "ttkbootstrap"], check=True)
        import ttkbootstrap as ttk  # повторная попытка
    except Exception as e:
        raise RuntimeError(f"Не удалось установить ttkbootstrap: {e}")

# Конфиг проекта (берём путь к ffmpeg из config.py)
try:
    from config import FFMPEG_PATH
except Exception:
    FFMPEG_PATH = r"ffmpeg"  # последний шанс — из PATH


# ============================ helpers ============================

_TIME_RE = re.compile(r"^(?:(\d{1,2}):)?([0-5]?\d):([0-5]?\d)$")  # HH:MM:SS или MM:SS


def _parse_time(text: str) -> str | None:
    """
    Нормализует время в формат HH:MM:SS. Поддерживает 'MM:SS' и 'HH:MM:SS'.
    Возвращает строку или None, если формат неверный.
    """
    s = (text or "").strip()
    m = _TIME_RE.match(s)
    if not m:
        return None
    hh = int(m.group(1) or 0)
    mm = int(m.group(2))
    ss = int(m.group(3))
    if mm > 59 or ss > 59:
        return None
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def _ffmpeg_exists() -> bool:
    if os.path.isabs(FFMPEG_PATH):
        return os.path.isfile(FFMPEG_PATH)
    # иначе надеемся на PATH
    return True


def _codec_args_for_ext(ext: str) -> list[str]:
    """
    Подбирает аудиокодек по расширению выходного файла.
    """
    e = ext.lower()
    if e == ".mp3":
        return ["-c:a", "libmp3lame", "-q:a", "0"]
    if e == ".wav":
        return ["-c:a", "pcm_s16le"]
    if e in (".m4a", ".aac"):
        return ["-c:a", "aac", "-b:a", "192k"]
    if e == ".flac":
        return ["-c:a", "flac"]
    # по умолчанию пусть выберет сам
    return ["-c:a", "aac", "-b:a", "192k"]


# ============================== GUI ==============================

class AudioCutterApp(ttk.Window):
    def __init__(self):
        # современная тёмная тема
        super().__init__(themename="darkly")
        self.title("Аудио-резак (FFmpeg)")
        self.geometry("640x470")

        # если ffmpeg лежит рядом с ffprobe — добавим в PATH
        ffdir = os.path.dirname(FFMPEG_PATH)
        if ffdir and ffdir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = ffdir + os.pathsep + os.environ.get("PATH", "")

        self._build_ui()

    # --- UI ---
    def _build_ui(self):
        main_pad = {"padx": 14, "pady": 10}

        # 1. Исходный файл
        f1 = ttk.LabelFrame(self, text=" 1. Исходный видеофайл ", padding=10)
        f1.pack(fill="x", **main_pad)
        f1.columnconfigure(0, weight=1)

        self.in_entry = ttk.Entry(f1)
        self.in_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(f1, text="Обзор…", command=self._browse_in, bootstyle="info-outline").grid(row=0, column=1)

        # 2. Время
        f2 = ttk.LabelFrame(self, text=" 2. Диапазон времени ", padding=10)
        f2.pack(fill="x", **main_pad)
        for c in (1, 3):
            f2.columnconfigure(c, weight=1)

        ttk.Label(f2, text="Начало:").grid(row=0, column=0, padx=4, pady=4, sticky="w")
        self.start_entry = ttk.Entry(f2)
        self.start_entry.grid(row=0, column=1, sticky="ew", padx=(0, 6))
        self.start_entry.insert(0, "00:00:00")

        ttk.Label(f2, text="Конец:").grid(row=0, column=2, padx=4, pady=4, sticky="w")
        self.end_entry = ttk.Entry(f2)
        self.end_entry.grid(row=0, column=3, sticky="ew")
        self.end_entry.insert(0, "00:00:10")

        ttk.Label(f2, text="Формат: HH:MM:SS или MM:SS", bootstyle="secondary").grid(
            row=1, column=0, columnspan=4, pady=(6, 0)
        )

        # 3. Куда сохранить
        f3 = ttk.LabelFrame(self, text=" 3. Выходной аудиофайл ", padding=10)
        f3.pack(fill="x", **main_pad)
        f3.columnconfigure(0, weight=1)

        self.out_entry = ttk.Entry(f3)
        self.out_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(f3, text="Сохранить как…", command=self._browse_out, bootstyle="info-outline").grid(row=0, column=1)

        # 4. Действие + статус
        f4 = ttk.Frame(self)
        f4.pack(fill="x", **main_pad)

        self.run_btn = ttk.Button(f4, text="Вырезать аудио", command=self._start, bootstyle="success")
        self.run_btn.pack(pady=(4, 10))

        self.status_var = tk.StringVar(value="Статус: Готов")
        ttk.Label(f4, textvariable=self.status_var).pack()

    # --- callbacks ---
    def _browse_in(self):
        path = filedialog.askopenfilename(
            title="Выберите видеофайл",
            filetypes=[("Видео", "*.mp4;*.mkv;*.avi;*.mov;*.webm;*.m4v;*.flv"), ("Все файлы", "*.*")]
        )
        if path:
            self.in_entry.delete(0, tk.END)
            self.in_entry.insert(0, path)

    def _browse_out(self):
        path = filedialog.asksaveasfilename(
            title="Куда сохранить аудио",
            defaultextension=".mp3",
            filetypes=[
                ("MP3", "*.mp3"),
                ("WAV", "*.wav"),
                ("AAC (m4a)", "*.m4a"),
                ("FLAC", "*.flac"),
                ("Все файлы", "*.*"),
            ],
        )
        if path:
            self.out_entry.delete(0, tk.END)
            self.out_entry.insert(0, path)

    def _start(self):
        self.run_btn.config(state="disabled")
        t = threading.Thread(target=self._do_cut, daemon=True)
        t.start()

    # --- core ---
    def _do_cut(self):
        try:
            in_path = (self.in_entry.get() or "").strip()
            out_path = (self.out_entry.get() or "").strip()
            t_start = _parse_time(self.start_entry.get())
            t_end = _parse_time(self.end_entry.get())

            if not in_path or not out_path or not t_start or not t_end:
                self._ui_error("Заполните все поля и проверьте формат времени.")
                return

            if not os.path.isfile(in_path):
                self._ui_error("Исходный файл не найден.")
                return

            if not _ffmpeg_exists():
                self._ui_error(f"FFmpeg не найден по пути:\n{FFMPEG_PATH}")
                return

            # проверим, что конец позже начала
            h1, m1, s1 = map(int, t_start.split(":"))
            h2, m2, s2 = map(int, t_end.split(":"))
            t1 = h1 * 3600 + m1 * 60 + s1
            t2 = h2 * 3600 + m2 * 60 + s2
            if t2 <= t1:
                self._ui_error("Время конца должно быть больше времени начала.")
                return

            self._set_status("Статус: Обработка…")

            ext = Path(out_path).suffix.lower()
            codec = _codec_args_for_ext(ext)

            # Команда FFmpeg
            # Замечание: расположение -ss/-to после -i даёт точный рез (медленнее, но корректнее для большинства контейнеров)
            cmd = [
                FFMPEG_PATH,
                "-y",
                "-hide_banner",
                "-nostdin",
                "-i", in_path,
                "-ss", t_start,
                "-to", t_end,
                "-vn", "-sn", "-dn",
                *codec,
                out_path,
            ]

            try:
                subprocess.run(
                    cmd,
                    check=True,
                    capture_output=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except subprocess.CalledProcessError as e:
                err = (e.stderr or b"").decode("utf-8", errors="ignore")
                self._ui_error(f"FFmpeg завершился с ошибкой:\n\n{err[:2000]}")
                return

            self._set_status("Статус: Готово")
            self._info(f"Аудиофрагмент сохранён:\n{out_path}")
        finally:
            self.run_btn.config(state="normal")

    # --- ui helpers ---
    def _set_status(self, text: str):
        self.after(0, lambda: self.status_var.set(text))

    def _ui_error(self, msg: str):
        self._set_status("Статус: Ошибка")
        self.after(0, lambda: messagebox.showerror("Ошибка", msg))

    def _info(self, msg: str):
        self.after(0, lambda: messagebox.showinfo("Готово", msg))


if __name__ == "__main__":
    try:
        # лёгкая проверка ffmpeg -version (не критично)
        try:
            subprocess.run(
                [FFMPEG_PATH, "-version"],
                check=True,
                capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass

        app = AudioCutterApp()
        app.mainloop()
    except Exception as e:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Критическая ошибка", str(e))
        root.destroy()
