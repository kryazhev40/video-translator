# voice_enhancer.py — пасс-тру, чтобы пайплайн не падал
from __future__ import annotations
import shutil
from typing import Callable, Optional

def maybe_enhance(inp_wav: str, out_wav: str, log: Callable[[str], None]) -> Optional[str]:
    """
    Копирует входной WAV в out_wav и возвращает путь к улучшенному файлу.
    Если улучшение выключено/ошибка — вернёт None, и пайплайн продолжит с исходником.
    """
    try:
        shutil.copyfile(inp_wav, out_wav)
        return out_wav
    except Exception as e:
        log(f"[Enhancer] Пропуск улучшения: {e}")
        return None
