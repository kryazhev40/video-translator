# pipeline.py — оркестратор конвейера (v13.3, без ударений в тексте/промптах)
# Новое:
#  - Атомарная запись SRT (без потери правок), безопасное копирование в папку назначения
#  - Робастный парсинг SRT и выравнивание с семантическими блоками
#  - Точный пропуск папки назначения при рекурсивном обходе (commonpath)
#  - Сайдкар VTT/SRT: если рядом лежит одноименный файл субтитров — берём его и ПРОПУСКАЕМ ASR
#  - Неброские улучшения логов и уборки временных файлов

from __future__ import annotations

import os
import io
import re
import shutil
import tempfile
import threading
import traceback
from typing import Callable, List, Optional, Dict, Tuple


# ---------- Шаги пайплайна ----------
# Робастный импорт распознавания: поддержка и новой whisper_transcribe, и старой transcribe_file
try:
    from transcription import whisper_transcribe  # современная функция
except (ImportError, AttributeError):
    try:
        from transcription import transcribe_file as _legacy_transcribe
    except Exception as e:
        raise ImportError(
            "В transcription.py не найдены ни whisper_transcribe, ни transcribe_file."
        ) from e

    def whisper_transcribe(audio_path: str, model_size: str) -> Tuple[List[Dict], str]:
        """
        Обертка для старого API transcribe_file.
        Старый transcribe_file мог возвращать либо только blocks, либо (blocks, lang).
        Приводим результат к (blocks, lang).
        """
        res = _legacy_transcribe(audio_path, model_size=model_size)
        if isinstance(res, tuple) and len(res) == 2:
            return res  # (blocks, lang)
        return res, "en"  # если язык не возвращается, подставим "en" по умолчанию

from translation import pipeline_translate_blocks, translate_filename
from tts import universal_tts_sync
from utils import group_blocks_into_sentences, save_srt
from media_utils import (
    extract_audio,
    extract_hq_audio,
    mix_audio,
    merge_audio_video,
)
from voice_enhancer import maybe_enhance


# ---------------- Безопасный доступ к конфигу ----------------
def _cfg(name: str, default):
    """Возвращает значение из config.py, если доступно, иначе default (без падений)."""
    try:
        from config import __dict__ as _C
        return _C.get(name, default)
    except Exception:
        return default


TTS_GAIN_DB = _cfg("TTS_GAIN_DB", 0.0)
KEEP_ORIGINAL_AUDIO = _cfg("KEEP_ORIGINAL_AUDIO", False)
AUDIO_BITRATE_KBPS = _cfg("AUDIO_BITRATE_KBPS", 192)
LANG_NAME_MAP = _cfg("LANG_NAME_MAP", {"en": "English", "ru": "Russian"})


# ---------------- Мелкие хелперы ----------------
def _background_db_from_percent(percent: int, min_db: float = -35.0, max_db: float = -8.0) -> float:
    """
    Перевод «громкости оригинала» из процента (0–100) в децибелы для AudioSegment.apply_gain().
    0% → ~-35 dB (практически неслышно), 100% → ~-8 dB (заметный фон).
    """
    p = max(0, min(100, int(percent)))
    return min_db + (p / 100.0) * (max_db - min_db)


def _atomic_write_text(path: str, text: str, encoding: str = "utf-8") -> None:
    """Атомарная запись текста: пишем в файл во временное имя и заменяем os.replace()."""
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".srt", dir=folder, text=True)
    try:
        with io.open(fd, "w", encoding=encoding, newline="") as f:
            if not text.endswith("\n"):
                text = text + "\n"
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        # если replace не выполнился
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


def _atomic_copy(src: str, dst: str) -> None:
    """Безопасная копия файла: копируем во временное имя в dst-папке и заменяем os.replace()."""
    folder = os.path.dirname(dst) or "."
    os.makedirs(folder, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".copy_", suffix=os.path.splitext(dst)[1] or ".tmp", dir=folder)
    os.close(fd)
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


# ---------------- Работа с SRT (парсинг/выравнивание) ----------------
def _parse_srt_time(t: str) -> float:
    """
    'HH:MM:SS,ms' -> seconds (float)
    Некорректные строки отдаются как 0.0
    """
    try:
        hh = int(t[0:2])
        mm = int(t[3:5])
        ss = int(t[6:8])
        ms = int(t[9:12])
        return hh * 3600 + mm * 60 + ss + ms / 1000.0
    except Exception:
        return 0.0


def _read_srt_blocks(path: str) -> List[Dict]:
    """
    Читает SRT в список блоков {'start': float, 'end': float, 'text': str}
    Где время в секундах.
    Терпим к CRLF/LF, пустым строкам, лишним номерам.
    """
    blocks: List[Dict] = []
    if not (path and os.path.isfile(path)):
        return blocks

    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            one: List[str] = []
            for raw in f:
                line = raw.rstrip("\r\n")
                if line.strip() == "":
                    if one:
                        b = _parse_one_srt_block(one)
                        if b:
                            blocks.append(b)
                        one = []
                else:
                    one.append(line)
            if one:
                b = _parse_one_srt_block(one)
                if b:
                    blocks.append(b)
    except Exception:
        # молча — наверху решим, что делать
        pass
    return blocks


def _parse_one_srt_block(lines: List[str]) -> Optional[Dict]:
    """
    Ожидается формат:
        1
        00:00:01,000 --> 00:00:02,000
        Text...
        More text...
    """
    if not lines:
        return None

    # строка времени — обычно вторая; но позволим искать в первых 3
    time_line = ""
    text_lines: List[str] = []
    # отсечем лидирующий номер, если он есть
    idx = 0
    if lines and lines[0].strip().isdigit():
        idx = 1

    # прямая проверка
    if len(lines) >= idx + 2 and "-->" in lines[idx + 1]:
        time_line = lines[idx + 1].strip()
        text_lines = [l.strip() for l in lines[idx + 2 :]]
    else:
        # fallback: ищем строку с --> в ближайших трех
        for j in range(idx, min(idx + 3, len(lines))):
            if "-->" in lines[j]:
                time_line = lines[j].strip()
                text_lines = [l.strip() for l in (lines[j + 1 :])]
                break
        if not time_line:
            return None

    try:
        t1, t2 = [s.strip() for s in time_line.split("-->")]
        start = _parse_srt_time(t1)
        end = _parse_srt_time(t2)
    except Exception:
        return None

    return {"start": start, "end": end, "text": "\n".join(text_lines).strip()}


def _overlap(a1: float, a2: float, b1: float, b2: float) -> float:
    """Пересечение отрезков [a1,a2] и [b1,b2] в секундах (не меньше 0)."""
    return max(0.0, min(a2, b2) - max(a1, b1))


def _align_srt_texts_to_semantic_blocks(
    srt_blocks: List[Dict],
    semantic_blocks: List[Dict],
    fallback_translations: List[str],
    log_func: Callable[[str], None],
) -> List[str]:
    """
    Возвращает список текстов для синтеза, выравнивая вручную отредактированный SRT к исходным
    семантическим блокам. Стратегия:
      1) Если длины совпадают — сопоставляем по индексу.
      2) Иначе для каждого sem-блока собираем все srt-блоки, пересекающиеся по времени, склеивая их текст.
      3) Если пересечений нет — оставляем исходный перевод.
    """
    if not srt_blocks:
        log_func("[SRT] Не удалось прочитать отредактированный SRT; используем изначальные переводы.")
        return fallback_translations

    if len(srt_blocks) == len(semantic_blocks):
        out = [b["text"] for b in srt_blocks]
        log_func(f"[SRT] Кол-во блоков совпало ({len(out)}). Используем тексты из SRT по индексу.")
        return out

    # выравнивание по времени
    log_func(
        f"[SRT] Кол-во блоков отличается (SRT={len(srt_blocks)} vs sem={len(semantic_blocks)}). "
        "Выполняю сопоставление по пересечению временных интервалов."
    )
    result: List[str] = []
    for sb in semantic_blocks:
        s1 = float(sb.get("start", 0.0))
        s2 = float(sb.get("end", s1))
        glued: List[str] = []
        for b in srt_blocks:
            o = _overlap(s1, s2, float(b["start"]), float(b["end"]))
            if o > 0:
                glued.append(b["text"])
        if glued:
            result.append("\n".join(glued).strip())
        else:
            # ничего не нашли — оставляем старый перевод
            result.append(fallback_translations[len(result)] if len(result) < len(fallback_translations) else "")
    return result


# ======================= NEW: чтение WebVTT ========================
_VTT_TIME_RE = re.compile(r"^(?:(\d{1,2}):)?([0-5]?\d):([0-5]?\d)[\.,](\d{1,3})$")


def _parse_vtt_time(t: str) -> float:
    """
    'HH:MM:SS.mmm' | 'MM:SS.mmm' (точка или запятая) -> seconds (float)
    Некорректные строки -> 0.0
    """
    s = (t or "").strip()
    m = _VTT_TIME_RE.match(s)
    if not m:
        return 0.0
    hh = int(m.group(1) or 0)
    mm = int(m.group(2) or 0)
    ss = int(m.group(3) or 0)
    ms = m.group(4)
    try:
        ms_i = int(ms.ljust(3, "0")[:3])  # нормализация до 3 знаков
    except Exception:
        ms_i = 0
    return hh * 3600 + mm * 60 + ss + ms_i / 1000.0


def _read_vtt_blocks(path: str) -> List[Dict]:
    """
    Читает WebVTT в список блоков {'start': float, 'end': float, 'text': str}
    Терпим к WEBVTT/NOTE/пустым строкам, ID-строке перед таймлайном, CRLF/LF.
    """
    blocks: List[Dict] = []
    if not (path and os.path.isfile(path)):
        return blocks

    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            raw_lines = [ln.rstrip("\r\n") for ln in f]
    except Exception:
        return blocks

    # выбрасываем заголовок WEBVTT и комментарии NOTE
    lines: List[str] = []
    for ln in raw_lines:
        s = (ln or "").strip()
        if not s and not lines:
            continue  # ведущие пустые
        if s.upper().startswith("WEBVTT") and not lines:
            continue
        if s.upper().startswith("NOTE"):
            continue
        lines.append(ln)

    # разбиваем на чанки пустыми строками
    cue: List[str] = []

    def _flush():
        nonlocal cue, blocks
        if not cue:
            return
        # возможный формат:
        # [ID?]
        # 00:00:01.000 --> 00:00:03.000 [settings]
        # text...
        # text...
        if len(cue) >= 2 and "-->" in cue[1]:
            time_line = cue[1]
            txt_lines = cue[2:]
        else:
            time_line = ""
            txt_lines = []
            lim = min(3, len(cue))
            for j in range(lim):
                if "-->" in cue[j]:
                    time_line = cue[j]
                    txt_lines = cue[j + 1 :]
                    break
            if not time_line:
                cue = []
                return
        try:
            left, right = [s.strip() for s in time_line.split("-->")]
            start = _parse_vtt_time(left.split()[0])
            end = _parse_vtt_time(right.split()[0])
        except Exception:
            cue = []
            return
        text = "\n".join([t.strip() for t in txt_lines]).strip()
        if text:
            blocks.append({"start": float(start), "end": float(end), "text": text})
        cue = []

    for ln in lines:
        if (ln or "").strip() == "":
            _flush()
        else:
            cue.append(ln)
    _flush()
    return blocks


# ======================= NEW: sidecar discovery ========================

def _try_load_sidecar_subs(video_path: str, log_func: Callable[[str], None]) -> Tuple[Optional[List[Dict]], Optional[str]]:
    """
    Ищем рядом с видео одно из: .vtt, .srt (тот же basename). Возвращаем (blocks, path) или (None, None).
    Приоритет: VTT -> SRT.
    """
    base, _ = os.path.splitext(video_path)
    candidates = [base + ext for ext in (".vtt", ".VTT", ".srt", ".SRT")]
    for cand in candidates:
        if os.path.isfile(cand):
            try:
                if cand.lower().endswith(".vtt"):
                    blocks = _read_vtt_blocks(cand)
                else:
                    blocks = _read_srt_blocks(cand)
                if blocks:
                    log_func(f"[SUBS] Найден файл субтитров: {os.path.basename(cand)} ({len(blocks)} блоков).")
                    return blocks, cand
            except Exception as e:
                log_func(f"[SUBS] Ошибка чтения '{os.path.basename(cand)}': {e}")
    return None, None


# ======================= NEW: грубая оценка языка ========================
_CYR_RE = re.compile(r"[А-Яа-яЁё]")
_LAT_RE = re.compile(r"[A-Za-z]")


def _guess_lang_from_blocks(blocks: List[Dict]) -> str:
    """Очень простая эвристика: больше кириллицы -> 'ru', иначе 'en'."""
    text = " ".join((b.get("text", "") or "") for b in blocks)
    cyr = len(_CYR_RE.findall(text))
    lat = len(_LAT_RE.findall(text))
    if cyr > lat * 1.2:
        return "ru"
    return "en"


# =====================================================================
#                          ОБРАБОТКА ОДНОГО ВИДЕО
# =====================================================================

def run_video_pipeline(
    video_path: str,
    dest_folder: str,
    translated_basename: str,
    whisper_model: str,
    log_func: Callable[[str], None],
    progress_update_func: Callable[[int], None],
    should_stop_event: threading.Event,
    mix_enabled: bool,
    original_volume_percent: int,
    cleanup_enabled: bool,
    tts_engine: str,
    silero_speaker: str,
    xtts_ref_audio_path: str,
    download_progress_callback: Callable[[str], None],
    edit_callback: Optional[Callable[[str], None]] = None,  # блокирующий вызов редактора SRT
) -> bool:
    """
    Полный цикл обработки одного видео:
      1) Получаем текст: берём сайдкар-субтитры (VTT/SRT) если есть, иначе ASR из LQ аудио.
      2) Переводим (адаптируем под дубляж).
      3) [Опционально] Даем пользователю отредактировать SRT (блокирующе).
      4) Синтезируем речь и подгоняем под тайминги (с учетом правок).
      5) (Опционально) Улучшаем голос.
      6) Смешиваем с оригиналом (опционально) и собираем финальное видео.
    Везде проверяем флаг остановки.
    """
    tmpdir: Optional[str] = None
    step_name = "Инициализация"

    try:
        # Гарантия на папку назначения
        os.makedirs(dest_folder, exist_ok=True)

        # Временная папка на весь файл
        tmpdir = tempfile.mkdtemp(prefix="video_translator_")
        log_func(f" > Временная папка: {tmpdir}")

        # Пути для артефактов
        temp_audio_path_lq = os.path.join(tmpdir, "audio_lq_16k.wav")
        temp_audio_path_hq = os.path.join(tmpdir, "audio_hq_48k.wav")
        output_tts_path = os.path.join(tmpdir, "synced_audio.wav")
        temp_srt_path = os.path.join(tmpdir, f"{translated_basename}.srt")
        final_video_path = os.path.join(dest_folder, f"{translated_basename}.mp4")
        final_srt_path = os.path.join(dest_folder, f"{translated_basename}.srt")

        # --- 1. Получение текста (Sidecar → ASR) ---
        step_name = "Получение текста"
        log_func(f"\n[1/6] {step_name}…")
        progress_update_func(12)

        # Пытаемся найти существующие субтитры рядом
        sidecar_blocks, sidecar_path = _try_load_sidecar_subs(video_path, log_func)
        if should_stop_event.is_set():
            return False

        if sidecar_blocks:
            # используем субтитры как семантические блоки (тайминги берём как есть)
            blocks = sidecar_blocks
            lang = _guess_lang_from_blocks(blocks)
            semantic_blocks = blocks
            lang_name = LANG_NAME_MAP.get(lang, lang or "Unknown")
            log_func(f"Использую субтитры (без ASR). Язык (эвристика): {lang_name}.")
            progress_update_func(28)
        else:
            # старый путь: извлечь аудио и распознать
            step_name = "Распознавание речи"
            extract_audio(video_path, temp_audio_path_lq)
            if should_stop_event.is_set():
                return False

            blocks, lang = whisper_transcribe(temp_audio_path_lq, whisper_model)
            if should_stop_event.is_set():
                return False
            if not blocks:
                raise ValueError("Распознавание речи вернуло пустой результат.")

            semantic_blocks = group_blocks_into_sentences(blocks)
            lang_name = LANG_NAME_MAP.get(lang, lang or "Unknown")
            log_func(f"Распознано {len(semantic_blocks)} блоков (язык: {lang_name}).")
            progress_update_func(28)

        # --- 2. Перевод и адаптация текста ---
        step_name = "Адаптация текста (LLM)"
        log_func(f"\n[2/6] {step_name}…")
        translations = pipeline_translate_blocks(
            semantic_blocks, LANG_NAME_MAP.get(lang, lang or "en"), log_func, should_stop_event.is_set
        )
        if should_stop_event.is_set():
            return False
        if not translations:
            raise RuntimeError("Перевод текста не удался. Проверьте лог ошибок LLM.")

        translated_srt_blocks = [
            {"start": b["start"], "end": b["end"], "text": t}
            for b, t in zip(semantic_blocks, translations)
        ]
        # Сохраняем исходный SRT во временный путь и атомарно дублируем в папку назначения
        save_srt(translated_srt_blocks, temp_srt_path)
        _atomic_copy(temp_srt_path, final_srt_path)
        log_func(f"Субтитры сохранены в: {final_srt_path}")
        progress_update_func(46)

        # --- 3. Опциональное редактирование пользователем ---
        if edit_callback is not None:
            step_name = "Редактирование текста"
            log_func(f"\n[3/6] {step_name}… Ожидаю завершения редактирования пользователем.")
            try:
                # Блокирующий вызов GUI: откроется окно и вернет управление после «Продолжить»
                edit_callback(temp_srt_path)
                # После выхода — перечитываем SRT
                edited_srt = _read_srt_blocks(temp_srt_path)
                translations = _align_srt_texts_to_semantic_blocks(
                    edited_srt, semantic_blocks, translations, log_func
                )
                # Обновим SRT в папке назначения (атомарно)
                try:
                    _atomic_copy(temp_srt_path, final_srt_path)
                    log_func("[SRT] Отредактированный файл скопирован в папку назначения (атомарно).")
                except Exception as e:
                    log_func(f"[SRT] Не удалось скопировать обновленный SRT: {e}")
            except Exception as e:
                log_func(f"[SRT] Ошибка во время редактирования: {e}. Продолжаю с исходным переводом.")
        progress_update_func(52)

        # --- 4. Синтез речи и синхронизация ---
        step_name = "Синтез речи"
        log_func(f"\n[4/6] {step_name}…")
        tts_ok = universal_tts_sync(
            semantic_blocks, translations, output_tts_path, log_func, should_stop_event.is_set,
            tts_engine, silero_speaker, xtts_ref_audio_path, download_progress_callback
        )
        if should_stop_event.is_set():
            return False
        if not tts_ok:
            raise RuntimeError("Синтез речи не удался (см. лог выше).")
        progress_update_func(72)

        # --- 4.1 Улучшение озвучки (опционально) ---
        step_name = "Улучшение голоса"
        enhanced_tts_path = os.path.join(tmpdir, "synced_audio_enh.wav")
        maybe = maybe_enhance(output_tts_path, enhanced_tts_path, log_func)
        if should_stop_event.is_set():
            return False
        if maybe:  # если что-то реально улучшилось — используем улучшенный файл
            output_tts_path = maybe
        progress_update_func(78)

        # --- 5. Микширование / Сборка ---
        if mix_enabled:
            step_name = "Микширование аудио"
            log_func(f"\n[5/6] {step_name}…")
            extract_hq_audio(video_path, temp_audio_path_hq)
            if should_stop_event.is_set():
                return False
            mixed_audio_path = os.path.join(tmpdir, "mixed_audio.wav")
            mix_audio(
                original_audio_path=temp_audio_path_hq,
                new_audio_path=output_tts_path,
                output_path=mixed_audio_path,
                background_volume_db=_background_db_from_percent(original_volume_percent),
                tts_gain_db=float(TTS_GAIN_DB),
            )
            final_audio_to_merge = mixed_audio_path
        else:
            step_name = "Сборка видео"
            log_func(f"\n[5/6] {step_name}…")
            final_audio_to_merge = output_tts_path

        progress_update_func(92)
        merge_audio_video(
            video_path, final_audio_to_merge, final_video_path,
            keep_original_audio=bool(KEEP_ORIGINAL_AUDIO),
            audio_bitrate_kbps=int(AUDIO_BITRATE_KBPS),
        )
        if should_stop_event.is_set():
            return False

        log_func(f"Финальное видео сохранено в: {final_video_path}")
        progress_update_func(100)
        return True

    except Exception:
        # Показываем этап и стек только если пользователь явно не нажал «Стоп»
        if not should_stop_event.is_set():
            base = os.path.basename(video_path)
            log_func(f"\n!!! КРИТИЧЕСКАЯ ОШИБКА при обработке {base} !!!")
            log_func(f"Этап: '{step_name}'")
            log_func(traceback.format_exc())
        return False
    finally:
        # Гарантированная уборка
        if cleanup_enabled and tmpdir and os.path.isdir(tmpdir):
            try:
                shutil.rmtree(tmpdir)
            except Exception as e:
                log_func(f"[ПРЕДУПРЕЖДЕНИЕ] Не удалось удалить временную папку {tmpdir}: {e}")
        elif not cleanup_enabled and tmpdir:
            log_func(f" > Промежуточные файлы сохранены в: {tmpdir}")


# =====================================================================
#                          ПАКЕТНАЯ ОБРАБОТКА
# =====================================================================

def run_batch_pipeline(
    source_path: str,
    dest_folder: str,
    whisper_model: str,
    log_func: Callable[[str], None],
    progress_update_func: Callable[[int], None],
    should_stop_event: threading.Event,
    on_finish_callback: Callable[..., None],
    mix_enabled: bool,
    original_volume_percent: int,
    cleanup_enabled: bool,
    tts_engine: str,
    silero_speaker: str,
    xtts_ref_audio_path: str,
    download_progress_callback: Callable[[str], None],
    edit_callback: Optional[Callable[[str], None]] = None,  # прокидывается в run_video_pipeline
) -> None:
    """
    Склеивает задачи (файлы), соблюдая структуру каталогов при пакетной обработке.
    Пропускает уже собранные файлы (наличие финального .mp4).
    Если задан edit_callback — после перевода для каждого видео будет открываться блокирующий редактор SRT.
    Точно пропускает папку назначения при рекурсивном обходе (os.path.commonpath).
    """
    try:
        log_func("\n" + "=" * 20 + " НАЧАЛО ПАКЕТНОЙ ОБРАБОТКИ v13.3 " + "=" * 20)

        # 1) Рекурсивный сбор видео
        all_video_files: List[str] = []
        is_dir_source = os.path.isdir(source_path)

        if is_dir_source:
            log_func(f"Рекурсивное сканирование папки: {source_path}…")
            abs_dest_folder = os.path.abspath(dest_folder)
            for root, _, files in os.walk(source_path):
                # Не заходим в папку назначения, если она вложена в источник
                root_abs = os.path.abspath(root)
                try:
                    if os.path.commonpath([abs_dest_folder, root_abs]) == abs_dest_folder:
                        # root находится внутри папки назначения — пропускаем
                        continue
                except ValueError:
                    # На случай разных дисков в Windows — игнор, не совпадет
                    pass

                for filename in sorted(files):
                    if filename.lower().endswith((".mp4", ".mkv", ".avi", ".mov", ".webm")):
                        all_video_files.append(os.path.join(root, filename))
        else:
            all_video_files.append(source_path)

        if not all_video_files:
            raise FileNotFoundError("В указанном источнике не найдено видеофайлов.")

        log_func(f"\nНайдено {len(all_video_files)} видео. Формирование списка задач…")

        # 2) Список задач с учетом структуры папок и переводом названий
        tasks: List[Dict[str, str]] = []
        for video_path in all_video_files:
            if should_stop_event.is_set():
                break

            original_basename = os.path.splitext(os.path.basename(video_path))[0]

            if is_dir_source:
                relative_dir = os.path.dirname(os.path.relpath(video_path, source_path))
                video_dest_folder = os.path.join(dest_folder, relative_dir)
            else:
                video_dest_folder = dest_folder

            translated_basename = translate_filename(original_basename, log_func)
            expected_output_path = os.path.join(video_dest_folder, f"{translated_basename}.mp4")

            if os.path.exists(expected_output_path):
                log_func(f"  > [Пропуск] '{original_basename}' → '{translated_basename}' уже существует.")
                continue

            tasks.append({"path": video_path, "name": translated_basename, "dest": video_dest_folder})

        if not tasks:
            log_func("\nВсе видео в источнике уже были обработаны.")
            on_finish_callback(is_success=True, message="Все видео уже обработаны!", title="Готово")
            return

        log_func(f"\nК обработке готово {len(tasks)} видео.")
        total_tasks, success_count = len(tasks), 0

        # 3) Выполнение
        for i, task in enumerate(tasks, start=1):
            if should_stop_event.is_set():
                break

            log_func("\n" + "-" * 15 + f" Работа над файлом {i}/{total_tasks}: {os.path.basename(task['path'])} " + "-" * 15)
            log_func(f"Папка назначения: '{task['dest']}'")

            # Гарантируем папку под конкретное видео (чтобы запись не упала)
            try:
                os.makedirs(task["dest"], exist_ok=True)
            except Exception as e:
                log_func(f"[Папка] Не удалось создать папку назначения '{task['dest']}': {e}")
                continue

            ok = run_video_pipeline(
                video_path=task["path"],
                dest_folder=task["dest"],
                translated_basename=task["name"],
                whisper_model=whisper_model,
                log_func=log_func,
                progress_update_func=progress_update_func,
                should_stop_event=should_stop_event,
                mix_enabled=mix_enabled,
                original_volume_percent=original_volume_percent,
                cleanup_enabled=cleanup_enabled,
                tts_engine=tts_engine,
                silero_speaker=silero_speaker,
                xtts_ref_audio_path=xtts_ref_audio_path,
                download_progress_callback=download_progress_callback,
                edit_callback=edit_callback,  # передаем в обработку одного видео
            )

            if ok:
                log_func(f"\n[Успех] Файл {os.path.basename(task['path'])} успешно обработан.")
                success_count += 1
            else:
                log_func(f"\n[Ошибка] Не удалось обработать файл {os.path.basename(task['path'])}. Смотрите лог выше.")

        log_func("\n\n" + "=" * 20 + " ПАКЕТНАЯ ОБРАБОТКА ЗАВЕРШЕНА " + "=" * 20)
        log_func(f"Итог: успешно обработано {success_count} из {total_tasks} видео.")
        on_finish_callback(
            is_success=True,
            message=f"Обработка завершена.\nУспешно: {success_count} из {total_tasks}",
            title="Завершено",
        )

    except Exception as e:
        log_func("\n!!! КРИТИЧЕСКАЯ ОШИБКА ПРИ ПОДГОТОВКЕ ПАКЕТА !!!")
        log_func(traceback.format_exc())
        on_finish_callback(is_success=False, message=f"Произошла критическая ошибка: {e}", title="Ошибка")
    finally:
        on_finish_callback(is_cleanup_call=True)
