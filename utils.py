# utils.py — вспомогательные утилиты пайплайна (БЕЗ УДАРЕНИЙ)
#
# Что внутри:
# - ensure_parent_dir: гарантия существования папки для файла.
# - group_blocks_into_sentences: объединение ASR-сегментов в осмысленные предложения
#   с анти-микроблок-логикой.
# - split_blocks_by_duration: разбиение списка блоков на чанки по длительности.
# - save_srt: сохранение субтитров в формате .srt.
# - apply_stress_rules: ПУСТО (возвращает исходный текст; никаких ударений).
#
# Важно: по просьбе пользователя ударения полностью отключены во всём проекте.

from __future__ import annotations

import os
import re
from typing import List, Dict
from pathlib import Path

import config as CFG


# ========================= ФАЙЛ/ПАПКИ =========================

def ensure_parent_dir(path: str | os.PathLike) -> Path:
    """
    Гарантирует существование родительской папки для файла.
    Возвращает Path к самому файлу.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# ========================= УДАРЕНИЯ: ОТКЛЮЧЕНО =========================

def apply_stress_rules(text: str) -> str:
    """
    Заглушка: никаких ударений не расставляем.
    Возвращаем текст как есть.
    """
    return text


# ========================= ГРУППИРОВКА СЕГМЕНТОВ =========================

# Завершители предложения
_SENT_END_RE = re.compile(r"[\.!\?…]+[\s»”\"')\]]*$", re.UNICODE)
# «Тяжёлая» пунктуация, при которой можно аккуратно завершить блок,
# если превысили лимит символов
_HEAVY_PUNCT_RE = re.compile(r"[\.!\?…:;]", re.UNICODE)

def _ends_sentence(text: str) -> bool:
    return bool(_SENT_END_RE.search(text.strip()))


def group_blocks_into_sentences(
    blocks: List[Dict],
    max_chars: int | None = None
) -> List[Dict]:
    """
    Объединяет мелкие блоки (Whisper) в более крупные предложения.
    Завершители предложения: . ! ? …  и переполнение max_chars.
    Анти-микроблок: не выпускаем блоки короче CFG.MIN_BLOCK_MS (кроме последнего).

    Входные блоки ожидаются со структурой:
      {'start': float, 'end': float, 'text': str, 'words': [ ... ] (опц.)}

    Выходные блоки имеют ту же структуру.
    """
    if not blocks:
        return []

    max_chars = int(max_chars if max_chars is not None else getattr(CFG, "MAX_SENTENCE_CHARS", 420))
    min_block_ms = int(getattr(CFG, "MIN_BLOCK_MS", 900))

    # Отсортируем на всякий случай
    blocks_sorted = sorted(blocks, key=lambda b: float(b.get("start", 0.0)))

    out: List[Dict] = []
    cur_text: str = ""
    cur_words: List[Dict] = []
    sent_start: float = float(blocks_sorted[0].get("start", 0.0))
    last_end: float = sent_start

    def _flush(end_time: float):
        nonlocal cur_text, cur_words, sent_start, last_end
        text = cur_text.strip()
        if text:
            out.append({
                "start": sent_start,
                "end": end_time,
                "text": text,
                "words": list(cur_words)
            })
        cur_text = ""
        cur_words = []
        sent_start = end_time
        last_end = end_time

    for idx, b in enumerate(blocks_sorted):
        t = (b.get("text") or "").strip()
        if not t:
            # пустые — просто двигаем хвост
            last_end = float(b.get("end", last_end))
            continue

        b_start = float(b.get("start", last_end))
        b_end = float(b.get("end", b_start))
        words = list(b.get("words") or [])

        # Если это первый кусок текущего предложения — фиксируем sent_start
        if not cur_text:
            sent_start = b_start

        # Добавляем текст
        sep = "" if not cur_text or cur_text.endswith((" ", "\n", "\t")) else " "
        cur_text += (sep + t)
        cur_words.extend(words)
        last_end = b_end

        # Условия флуша:
        #  1) «естественный» конец предложения по пунктуации
        #  2) переполнение max_chars → пытаемся завершить по «тяжёлой» пунктуации,
        #     иначе — жёстко режем
        should_flush = False
        if _ends_sentence(cur_text):
            should_flush = True
        elif len(cur_text) >= max_chars:
            # Если есть «тяжёлая» пунктуация — завершим, иначе ждём ещё один блок
            should_flush = bool(_HEAVY_PUNCT_RE.search(t))

        if should_flush:
            # Анти-микроблок: если слишком коротко — не флушим, попробуем слить со следующим
            dur_ms = int(round((last_end - sent_start) * 1000.0))
            if dur_ms < min_block_ms and idx < len(blocks_sorted) - 1:
                continue
            _flush(last_end)

    # Хвост
    if cur_text.strip():
        _flush(last_end)

    # Доп. проход: если последний блок слишком короткий — слить с предыдущим
    if len(out) >= 2 and int(round((out[-1]["end"] - out[-1]["start"]) * 1000)) < min_block_ms:
        tail = out.pop()
        prev = out.pop()
        merged = {
            "start": prev["start"],
            "end": tail["end"],
            "text": (prev["text"].rstrip() + " " + tail["text"].lstrip()).strip(),
            "words": (prev.get("words") or []) + (tail.get("words") or [])
        }
        out.append(merged)

    return out


# ========================= ЧАНКИ ПО ДЛИТЕЛЬНОСТИ =========================

def split_blocks_by_duration(blocks: List[Dict], max_minutes: int = 20) -> List[List[Dict]]:
    """
    Делит список блоков на чанки так, чтобы суммарная длительность каждого чанка
    не превышала max_minutes.
    """
    if not blocks:
        return []

    limit = max(1, int(max_minutes)) * 60.0  # в секундах
    batches: List[List[Dict]] = []
    cur: List[Dict] = []
    cur_start = float(blocks[0]["start"])
    cur_end = cur_start

    def cur_duration_sec() -> float:
        return max(0.0, cur_end - cur_start)

    for b in blocks:
        b_start = float(b.get("start", 0.0))
        b_end = float(b.get("end", b_start))
        if not cur:
            cur = [b]
            cur_start = b_start
            cur_end = b_end
            continue

        prospective_end = b_end
        if (prospective_end - cur_start) > limit and cur:
            batches.append(cur)
            cur = [b]
            cur_start = b_start
            cur_end = b_end
        else:
            cur.append(b)
            cur_end = prospective_end

    if cur:
        batches.append(cur)

    # На всякий: если какой-то блок сам по себе длиннее лимита — он будет отдельным чанком.
    return batches


# ========================= СУБТИТРЫ (SRT) =========================

def _fmt_time_srt(sec: float) -> str:
    if sec < 0:
        sec = 0.0
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000.0))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def save_srt(blocks: List[Dict], path: str) -> None:
    """
    Сохраняет список блоков в .srt.
    Ожидается: {'start': float, 'end': float, 'text': str}
    """
    ensure_parent_dir(path)
    lines: List[str] = []
    for i, b in enumerate(blocks, 1):
        start = _fmt_time_srt(float(b.get("start", 0.0)))
        end = _fmt_time_srt(float(b.get("end", 0.0)))
        text = (b.get("text") or "").strip()
        if not text:
            text = " "
        lines.append(str(i))
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")  # пустая строка-разделитель

    Path(path).write_text("\n".join(lines), encoding="utf-8")
