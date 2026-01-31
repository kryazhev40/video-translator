# main.py — запуск приложения, проверка ffmpeg и импорт GUI
from __future__ import annotations

import os
import sys
import subprocess
import shutil
from pathlib import Path
import tkinter as tk
from tkinter import messagebox


def _show_fatal(title: str, text: str) -> None:
    """Показывает модальное окно с ошибкой; в headless — печать в stderr."""
    try:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(title, text)
        root.destroy()
    except Exception:
        print(f"{title}: {text}", file=sys.stderr)


def _probe_ffmpeg(path: str) -> bool:
    """Проверка, что по пути есть рабочий ffmpeg."""
    try:
        subprocess.run([path, "-version"], check=True, capture_output=True)
        return True
    except FileNotFoundError:
        return False
    except subprocess.CalledProcessError:
        return False


def _pick_working_ffmpeg() -> str | None:
    """
    Возвращает рабочий путь до ffmpeg:
      1) из config.py (FFMPEG_PATH)
      2) из локальной папки сборки (если есть)
      3) из PATH (shutil.which)
    """
    try:
        from config import FFMPEG_PATH as CFG_FFMPEG_PATH
    except Exception:
        CFG_FFMPEG_PATH = ""

    candidates: list[str] = []
    if CFG_FFMPEG_PATH:
        candidates.append(str(CFG_FFMPEG_PATH).strip().strip('"'))

    here = Path(__file__).resolve().parent
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    candidates += [
        str(here / "ffmpeg-7.1.1-essentials_build" / "bin" / exe),
        str(here / "ffmpeg-7.1.1-essentials_build" / exe),
    ]

    which = shutil.which("ffmpeg")
    if which:
        candidates.append(which)

    seen: set[str] = set()
    for c in candidates:
        if not c or c in seen:
            continue
        seen.add(c)
        if _probe_ffmpeg(c):
            return c
    return None


def main() -> int:
    ffmpeg_path = _pick_working_ffmpeg()
    if not ffmpeg_path:
        _show_fatal(
            "FFmpeg не найден",
            "Не удалось обнаружить рабочий ffmpeg.\n"
            "Укажите FFMPEG_PATH в config.py или установите ffmpeg в систему.",
        )
        return 1

    # Добавим директорию ffmpeg в PATH текущего процесса
    os.environ["PATH"] = str(Path(ffmpeg_path).parent) + os.pathsep + os.environ.get("PATH", "")

    try:
        from gui import VideoTranslatorGUI  # корректный импорт класса из gui.py
    except Exception as e:
        _show_fatal("Ошибка GUI", f"Не удалось импортировать интерфейс:\n{e}")
        return 2

    try:
        app = VideoTranslatorGUI()
        app.mainloop()
        return 0
    except Exception as e:
        _show_fatal("Критическая ошибка", str(e))
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
