# transcription.py — распознавание речи (faster-whisper, CPU)
from __future__ import annotations

import os
import multiprocessing as mp
from pathlib import Path
from typing import List, Dict, Callable, Optional

# ВАЖНО: импортируем и модель, и типы сегментов
from faster_whisper import WhisperModel
try:
    # типы есть в пакете, но не всегда индексируются PyCharm — это ок
    from faster_whisper.transcribe import Segment, Word  # type: ignore
except Exception:
    Segment = object  # type: ignore
    Word = object     # type: ignore


def _pin_threads_to_all_cores():
    """Задействовать все ядра для BLAS/OMP."""
    n = os.cpu_count() or mp.cpu_count() or 4
    val = str(n)
    os.environ.setdefault("OMP_NUM_THREADS", val)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", val)
    os.environ.setdefault("MKL_NUM_THREADS", val)
    os.environ.setdefault("NUMEXPR_NUM_THREADS", val)
    return n


def create_whisper_model(
    size: str = "medium",
    *,
    device: str = "cpu",
    compute_type: str = "int8",  # int8/int8_float16/float32 — на CPU int8 быстрее всего
    cpu_threads: Optional[int] = None,
    num_workers: Optional[int] = None,
) -> WhisperModel:
    cores = _pin_threads_to_all_cores()
    cpu_threads = cpu_threads or cores
    num_workers = num_workers or max(1, cores // 2)
    # сам объект модели
    return WhisperModel(
        size,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
        num_workers=num_workers,
    )


def transcribe_file(
    audio_path: str | Path,
    *,
    model: WhisperModel | None = None,
    model_size: str = "medium",
    language: str | None = None,             # "en", "ru", None=auto
    beam_size: int = 1,
    vad_filter: bool = True,
    log: Callable[[str], None] = print,
) -> List[Dict]:
    """
    Возвращает список сегментов словаря вида:
      {"start": float, "end": float, "text": str,
       "words": [{"start": float, "end": float, "word": str}]}
    """
    audio_path = str(audio_path)
    if model is None:
        log(f"[ASR] Загрузка модели faster-whisper: {model_size} (CPU)")
        model = create_whisper_model(model_size)

    log("[ASR] Распознавание…")
    segments_iter, info = model.transcribe(
        audio_path,
        language=language,
        beam_size=beam_size,
        vad_filter=vad_filter,
        word_timestamps=True,
    )

    out: List[Dict] = []
    for seg in segments_iter:  # type: Segment
        # seg.start/seg.end — float (секунды), seg.text — str
        words_list = []
        if getattr(seg, "words", None):
            for w in seg.words:  # type: Word
                words_list.append({
                    "start": float(getattr(w, "start", 0.0)),
                    "end": float(getattr(w, "end", 0.0)),
                    "word": str(getattr(w, "word", "")),
                })
        out.append({
            "start": float(getattr(seg, "start", 0.0)),
            "end": float(getattr(seg, "end", 0.0)),
            "text": str(getattr(seg, "text", "")).strip(),
            "words": words_list,
        })

    log(f"[ASR] Готово: {len(out)} сегм., язык: {getattr(info, 'language', 'auto')}")
    return out
