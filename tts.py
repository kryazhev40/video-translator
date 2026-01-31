# tts.py — Edge/Silero/XTTS + сверхточная укладка в окно (timefit) и БЕЗОПАСНЫЙ «перелив» времени
# Полный переписанный вариант с улучшениями устойчивости и качества
# - Безопасный запуск edge_tts в средах с активным event loop (Jupyter/GUI)
# - Учёт EDGE_TTS_RATE в предварительной оценке длительности блока
# - Более строгая логика «перелива» (borrow) из соседнего окна
# - Консервативный лимит длины чанка для Edge (уменьшен до 1800 по умолчанию)
# - Аккуратные фейды/склейка, страховки и детальные логи
from __future__ import annotations

import os
import re
import shutil
import tempfile
import subprocess
from pathlib import Path
from typing import List, Dict, Callable, Optional

from pydub import AudioSegment

# ---------------------------- базовые конфиги из config.py ----------------------------
from config import (
    FFMPEG_PATH,
    TTS_SR,
    TTS_BACKEND,
    EDGE_TTS_FAILOVER_TO_SILERO,
    TIME_STRETCH_BACKEND,
    TIME_STRETCH_ALLOW_SLOWDOWN,
    # Edge params
    EDGE_TTS_VOICE, EDGE_TTS_RATE, EDGE_TTS_PITCH, EDGE_TTS_VOLUME,
    EDGE_TTS_SENTENCE_PAUSE_MS, EDGE_TTS_MAX_CHARS,
    # (гейн применяем на готовом кусочке)
    TTS_GAIN_DB,
)

# Точная укладка и подсказки пауз (если доступны)
from timefit import fit_to_window
from aligner import get_punctuation_positions_ms

# ---------------------------- безопасный доступ к доп-конфигаМ -------------------------
# Новые настройки читаем МЯГКО (чтобы не падать, если их нет в config.py).
try:
    from config import __dict__ as _C
except Exception:
    _C = {}

def _cfg(name: str, default):
    return _C.get(name, default)

# Оценка длительности по символам (мс/символ)
# Для ru обычно ~52–62 мс/симв, для en ~42–50 мс/симв.
_EST_MS_PER_CHAR_DEFAULTS = {"ru": 58, "en": 46}

def _est_ms_per_char_for(lang: str) -> int:
    return int(_cfg("EST_MS_PER_CHAR", _EST_MS_PER_CHAR_DEFAULTS.get((lang or "").lower(), 55)))

# Минимальный пол «длительности» окна (на случай сверхкоротких окошек)
MIN_BLOCK_FLOOR_MS: int = int(_cfg("MIN_BLOCK_FLOOR_MS", 360))

# «Перелив» из следующего окна: не больше такой доли от его реального профицита и не больше абсолютного лимита
BORROW_FRACTION_NEXT: float = float(_cfg("BORROW_FRACTION_NEXT", 0.65))
BORROW_MAX_NEXT_MS: int = int(_cfg("BORROW_MAX_NEXT_MS", 900))

# Защитная «подушка» следующего окна, чтобы «не повредить слова» в нём
SAFE_HEADROOM_MS: int = int(_cfg("SAFE_HEADROOM_MS", 180))

# SLACK для стыков/догонки до начала окна
JOIN_SLACK_MS: int = int(_cfg("JOIN_SLACK_MS", 160))

# Консервативный лимит для одной порции текста в Edge (если в конфиге не цифра)
DEFAULT_EDGE_MAX_CHARS = 1800

# ============================= pydub / ffmpeg =============================
AudioSegment.converter = FFMPEG_PATH
try:
    AudioSegment.ffmpeg = FFMPEG_PATH
    ffprobe_guess = str(Path(FFMPEG_PATH).with_name("ffprobe.exe"))
    if os.path.exists(ffprobe_guess):
        AudioSegment.ffprobe = ffprobe_guess
except Exception:
    pass

_ffdir = os.path.dirname(FFMPEG_PATH)
if _ffdir and _ffdir not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _ffdir + os.pathsep + os.environ.get("PATH", "")

# =============================== helpers =================================

def _ensure_48k_stereo(a: AudioSegment) -> AudioSegment:
    """Гарантируем 48k/стерео, ошибки — мягко игнорируем."""
    try:
        if a.frame_rate != 48000:
            a = a.set_frame_rate(48000)
        if a.channels != 2:
            a = a.set_channels(2)
    except Exception:
        pass
    return a

def _pad_or_trim(a: AudioSegment, target_ms: int) -> AudioSegment:
    """Под/обрез до target_ms."""
    target_ms = max(0, int(target_ms))
    if len(a) < target_ms:
        return a + AudioSegment.silent(duration=target_ms - len(a))
    if len(a) > target_ms:
        return a[:target_ms]
    return a

def _safe_preview(text: str, n: int = 64) -> str:
    """Компактный превью-текст для логов."""
    t = (text or "").strip()
    t = re.sub(r"\s+", " ", t)
    return t[:n] + ("..." if len(t) > n else "")

def _to_wav_48k_stereo(inp: str, outp: str) -> None:
    """Конверт в 48k/2ch WAV через ffmpeg."""
    subprocess.run(
        [FFMPEG_PATH, "-y", "-i", inp, "-ar", "48000", "-ac", "2", outp],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

def _ms_from_seconds(v) -> int:
    """Секунды → мс (безопасно)."""
    try:
        return int(max(0.0, float(v) * 1000.0))
    except Exception:
        return 0

# -------------------- текст-преп и сплит для Edge --------------------

_RX_WS = re.compile(r"\s+")
_RX_URL = re.compile(r"https?://\S+")
_RX_CODE_INLINE = re.compile(r"`[^`]*`")
_RX_CODE_BLOCK  = re.compile(r"```.*?```", re.DOTALL)
_RX_TAGS = re.compile(r"<[^>]+>")
_RX_BRACKETS = re.compile(r"\[[^\]]*\]")
_RX_CURLY = re.compile(r"\{[^}]*\}")
_RX_QUOTES = re.compile(r"[“”«»\"']")

_RX_SPLIT_MAIN = re.compile(r"(?<=[\.\!\?\…:;])\s+")
_RX_SPLIT_FALLBACK = re.compile(r"(?<=,)\s+")

def _clean_text(s: str) -> str:
    """Очищаем текст от ссылок/разметки/скобок, нормализуем пробелы/кавычки/тире."""
    if not s:
        return ""
    s = s.replace("ˈ", "").replace("+", "")
    s = _RX_URL.sub(" ", s)
    s = _RX_CODE_BLOCK.sub(" ", s)
    s = _RX_CODE_INLINE.sub(" ", s)
    s = _RX_BRACKETS.sub(" ", s)
    s = _RX_CURLY.sub(" ", s)
    s = _RX_TAGS.sub(" ", s)
    s = s.replace("—", "-").replace("–", "-")
    s = _RX_QUOTES.sub("", s)
    s = _RX_WS.sub(" ", s).strip()
    return s

def _only_punct_or_empty(s: str) -> bool:
    """Проверяем, что в строке нет букв/цифр (только пунктуация/пусто)."""
    if not s or not s.strip():
        return True
    return not re.search(r"[A-Za-zА-Яа-я0-9]", s)

def _split_sentences(text: str, max_chars: int) -> List[str]:
    """
    Делим текст на части для Edge:
    - сначала по . ! ? … : ;
    - если всё равно длинно — дорезаем по запятым
    - остатки режем жёстко по max_chars
    """
    text = _clean_text(text)
    if not text:
        return []
    parts = [p.strip() for p in _RX_SPLIT_MAIN.split(text) if p.strip()]
    out: List[str] = []
    for p in parts:
        if len(p) <= max_chars:
            out.append(p)
        else:
            sub = _RX_SPLIT_FALLBACK.split(p)
            buf = ""
            for frag in sub:
                if not buf:
                    buf = frag
                elif len(buf) + 2 + len(frag) <= max_chars:
                    buf = f"{buf}, {frag}"
                else:
                    out.append(buf); buf = frag
            if buf:
                out.append(buf)
    really: List[str] = []
    for p in out:
        if len(p) <= max_chars:
            really.append(p)
        else:
            for i in range(0, len(p), max_chars):
                really.append(p[i:i+max_chars])
    return really

# ----------------- нормализация rate/pitch/volume -----------------

def _normalize_pct(v, lo: int, hi: int, default: int = 0) -> str:
    s = str(v or "").strip().lower().replace(" ", "")
    if s.endswith("%"):
        try:
            n = int(s[:-1])
        except Exception:
            n = default
    else:
        try:
            n = int(float(s))
        except Exception:
            n = default
    n = max(lo, min(hi, n))
    return f"{n:+d}%"

def _normalize_rate(v) -> str:
    return _normalize_pct(v, -50, 50, 0)

def _normalize_pitch(v) -> str:
    s = str(v or "").strip().replace(" ", "").lower()
    if s.endswith("hz"):
        try:
            n = int(s[:-2])
        except Exception:
            n = 0
    else:
        try:
            n = int(float(s))
        except Exception:
            n = 0
    n = max(-300, min(300, n))
    return f"{n:+d}Hz"

def _normalize_volume(v) -> str:
    named = {"default": 0, "x-soft": -50, "soft": -25, "medium": 0, "loud": 25, "x-loud": 50}
    s = str(v or "").strip().lower()
    if s in named:
        return f"{named[s]:+d}%"
    return _normalize_pct(s, -50, 50, 0)

def _is_neutral_rate(rate: str) -> bool:
    s = (rate or "").strip()
    return s in {"0%", "+0%", "-0%"}

def _is_neutral_pitch(pitch: str) -> bool:
    s = (pitch or "").strip()
    return s in {"0Hz", "+0Hz", "-0Hz"}

def _is_neutral_volume(volume: str) -> bool:
    s = (volume or "").strip()
    return s in {"0%", "+0%", "-0%"}

# ========================= Доп. утилиты для оценки =========================

def _run_async_safely(coro):
    """
    Безопасный запуск async-корутин в средах с уже работающим event loop.
    Если лупа нет — обычный asyncio.run; если есть — запускаем в отдельном потоке.
    """
    import asyncio, threading
    try:
        asyncio.get_running_loop()
        in_loop = True
    except RuntimeError:
        in_loop = False

    if not in_loop:
        return asyncio.run(coro)

    result = {"err": None}
    def _worker():
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(coro)
        except Exception as e:
            result["err"] = e
        finally:
            try:
                loop.close()
            except Exception:
                pass
    t = threading.Thread(target=_worker, daemon=True)
    t.start(); t.join()
    if result["err"]:
        raise result["err"]

def _edge_rate_factor(rate: str) -> float:
    """
    Перевод EDGE_TTS_RATE в множитель длительности:
    +20% → быстрее → требуемое время уменьшается (примерно 1/(1+0.2)).
    Нижний предел 0.5 для страховки.
    """
    m = re.match(r"^\s*([+-]?\d+)\s*%\s*$", str(rate or "0"))
    if not m:
        return 1.0
    p = int(m.group(1))
    return 1.0 / max(0.5, 1.0 + p/100.0)

# =============================== Edge TTS ===============================

def _edge_mp3(text: str, mp3_path: str, voice: str, rate: str, pitch: str, volume: str,
              log: Callable[[str], None], tries: int = 2) -> None:
    """
    Надёжная запись MP3 через edge_tts с несколькими попытками.
    Не передаём нулевые параметры (обход багов в edge_tts).
    Запуск — через _run_async_safely (устойчиво в средах с активным event loop).
    """
    import time
    import edge_tts

    async def _run():
        kwargs = {"voice": voice}
        if not _is_neutral_rate(rate):
            kwargs["rate"] = rate
        if not _is_neutral_pitch(pitch):
            kwargs["pitch"] = pitch
        if not _is_neutral_volume(volume):
            kwargs["volume"] = volume
        tts = edge_tts.Communicate(text=text, **kwargs)
        await tts.save(mp3_path)

    last_err: Optional[Exception] = None
    for attempt in range(1, tries + 1):
        try:
            _run_async_safely(_run())
            return
        except Exception as e:
            last_err = e
            log(f"[EdgeTTS][WARN] попытка {attempt}/{tries} не удалась: {e}")
            time.sleep(0.6 * attempt)
    raise last_err or RuntimeError("Edge TTS unknown error")

def _speak_edge(text: str, out_wav: str, log: Callable[[str], None]) -> None:
    """
    Прямой синтез через edge_tts: разбиваем на части, между ними ставим паузу,
    конвертируем в WAV 48k/stereo, суммируем и применяем общий гейн.
    """
    max_chars = int(EDGE_TTS_MAX_CHARS) if str(EDGE_TTS_MAX_CHARS).isdigit() else DEFAULT_EDGE_MAX_CHARS
    chunks = _split_sentences(text, max_chars)
    if not chunks:
        AudioSegment.silent(duration=10).set_frame_rate(48000).set_channels(2).export(out_wav, format="wav")
        return

    pause = AudioSegment.silent(duration=int(EDGE_TTS_SENTENCE_PAUSE_MS))
    voice = str(EDGE_TTS_VOICE or "ru-RU-SvetlanaNeural").strip()
    rate  = _normalize_rate(EDGE_TTS_RATE)
    pitch = _normalize_pitch(EDGE_TTS_PITCH)
    volume = _normalize_volume(EDGE_TTS_VOLUME)

    parts: List[AudioSegment] = []
    with tempfile.TemporaryDirectory(prefix="edge_tts_") as td:
        for i, chunk in enumerate(chunks, 1):
            clean = _clean_text(chunk)
            if not clean:
                continue
            mp3 = os.path.join(td, f"p{i:03d}.mp3")
            wav = os.path.join(td, f"p{i:03d}.wav")
            log(f"[EdgeTTS] synth {i}/{len(chunks)} ({len(clean)} симв.)…")
            _edge_mp3(clean, mp3, voice, rate, pitch, volume, log)
            _to_wav_48k_stereo(mp3, wav)
            parts.append(AudioSegment.from_wav(wav))
            if i < len(chunks):
                parts.append(pause)

    if not parts:
        AudioSegment.silent(duration=10).set_frame_rate(48000).set_channels(2).export(out_wav, format="wav")
        return

    mix = parts[0]
    for s in parts[1:]:
        mix += s

    # общий гейн
    try:
        gain = float(TTS_GAIN_DB)
    except Exception:
        gain = 0.0
    if abs(gain) > 1e-6:
        mix = mix.apply_gain(gain)

    mix.set_frame_rate(48000).set_channels(2).export(out_wav, format="wav")

# ============================== Silero TTS ==============================

_silero_blocked = False  # отключим после первой неудачи, чтобы не спамить

def _silero_available(log: Callable[[str], None]) -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception as e:
        log(f"[Silero] PyTorch недоступен: {e}")
        return False

def _preload_silero(log: Callable[[str], None]) -> bool:
    if globals().get("_silero_model") is not None:
        return True
    if not _silero_available(log):
        return False
    try:
        import torch
        log("[Silero] Загрузка модели…")
        torch.hub.set_dir(str(Path(__file__).parent / "models" / "torch"))
        model, _ = torch.hub.load("snakers4/silero-models", "silero_tts", language="ru", speaker="v4_ru")
        model.to("cpu")
        globals()["_silero_model"] = model
        log("[Silero] Готово.")
        return True
    except Exception as e:
        log(f"[Silero] Не удалось загрузить модель: {e}")
        return False

def _speak_silero(text: str, out_wav: str, speaker: str, log: Callable[[str], None]) -> None:
    if _silero_blocked:
        raise RuntimeError("Silero отключён после неудачной загрузки.")
    if not _preload_silero(log):
        # навсегда отключим на этот запуск
        globals()["_silero_blocked"] = True
        raise RuntimeError("Silero недоступен в этом окружении.")
    clean = (text or "").replace("ˈ", "").replace("+", "")
    globals()["_silero_model"].save_wav(
        text=clean, speaker=speaker, sample_rate=int(TTS_SR), audio_path=out_wav
    )

# =============================== XTTS ===================================

_xtts_blocked = False

def _xtts_available(log: Callable[[str], None]) -> bool:
    try:
        import TTS  # noqa: F401
        return True
    except Exception as e:
        log(f"[XTTS] Библиотека Coqui TTS недоступна: {e}")
        return False

def _preload_xtts(log: Callable[[str], None], download_progress: Callable[[str], None]) -> bool:
    if globals().get("_xtts_model") is not None:
        return True
    if not _xtts_available(log):
        return False
    try:
        import torch
        from huggingface_hub import list_repo_files, hf_hub_download, HfFolder
        from TTS.api import TTS as COQUI_TTS

        model_path = Path(__file__).parent / "models" / "tts" / "tts_models--multilingual--multi-dataset--xtts_v2"
        cfg = model_path / "config.json"
        if not cfg.exists():
            repo_id = "coqui/XTTS-v2"
            model_path.mkdir(parents=True, exist_ok=True)
            token = HfFolder.get_token()
            download_progress("Получение списка файлов модели...")
            files = list_repo_files(repo_id=repo_id, repo_type="model", token=token)
            for i, fn in enumerate(files):
                if (model_path / fn).exists():
                    continue
                download_progress(f"Скачивание {i+1}/{len(files)}: {fn}...")
                hf_hub_download(repo_id=repo_id, filename=fn, local_dir=model_path,
                                local_dir_use_symlinks=False, resume_download=True, token=token)
        log(f"[XTTS] Загрузка модели из {model_path}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = COQUI_TTS(model_path=str(model_path), config_path=str(cfg)).to(device)
        globals()["_xtts_model"] = model
        globals()["_xtts_device"] = device
        log(f"[XTTS] Готово (device={device}).")
        return True
    except Exception as e:
        log(f"[XTTS] Не удалось подготовить модель: {e}")
        return False

def _speak_xtts(text: str, out_wav: str, ref_wav: str,
                log: Callable[[str], None],
                download_progress: Callable[[str], None]) -> None:
    if _xtts_blocked:
        raise RuntimeError("XTTS отключён после неудачной загрузки.")
    if not _preload_xtts(log, download_progress):
        globals()["_xtts_blocked"] = True
        raise RuntimeError("XTTS недоступен.")
    clean = (text or "").replace("ˈ", "").replace("+", "")
    globals()["_xtts_model"].tts_to_file(text=clean, file_path=out_wav,
                                         speaker_wav=ref_wav, language="ru")

# =========================== ОСНОВНОЙ СИНХРОН ===========================

def universal_tts_sync(
    semantic_blocks: List[Dict],           # [{'start': float, 'end': float, 'text': str, ...}, ...]
    translations: List[str],               # строка-на-строку к semantic_blocks
    wav_out: str,                          # итоговый WAV 48k/2ch
    log: Callable[[str], None],
    should_stop: Callable[[], bool],
    tts_engine: str,                       # "Edge (...)" | "Silero (...)" | "XTTS (...)" (подписи из GUI)
    silero_speaker: str,
    xtts_ref_audio_path: str,
    download_progress_callback: Callable[[str], None],
    *,
    lang_for_alignment: str = "ru",
) -> bool:
    """
    Новая стратегия (с безопасным переливом):
      • Предварительно оцениваем требуемую длительность блока по числу «полезных» символов (учитываем скорость EDGE).
      • Если блок НЕ влезает — одалживаем у следующего окна, НО только если у него останется
        не меньше (его требуемая длительность + SAFE_HEADROOM_MS) и минимум MIN_BLOCK_FLOOR_MS.
      • Стыки — мягкие (fade in/out + crossfade). Точная укладка — через timefit.
      • Паузы/пунктуация учитываются, если aligner доступен.
    """
    n = len(semantic_blocks)
    if n == 0:
        return False

    EST_MS_PER_CHAR = _est_ms_per_char_for(lang_for_alignment)

    # --- Пред-оценка окон и «нужной длительности» (учтём EDGE_TTS_RATE) ---
    rate_eff = _normalize_rate(EDGE_TTS_RATE)
    rate_factor = _edge_rate_factor(rate_eff)

    win_ms: List[int] = []
    need_ms_est: List[int] = []
    for i, blk in enumerate(semantic_blocks):
        start_ms = _ms_from_seconds(blk.get("start", 0.0))
        end_ms   = _ms_from_seconds(blk.get("end", 0.0))
        target   = max(0, end_ms - start_ms)
        win_ms.append(target)
        txt = translations[i] if i < len(translations) else ""
        est_raw = len(_clean_text(txt)) * EST_MS_PER_CHAR
        est = max(MIN_BLOCK_FLOOR_MS, int(est_raw * rate_factor))
        need_ms_est.append(est)

    # Сколько «уже заняли» у каждого окна из предыдущего шага
    borrowed_from_prev = [0] * n

    pieces: List[AudioSegment] = []
    cursor_ms = 0
    last_end_ms = _ms_from_seconds(semantic_blocks[-1].get("end", 0.0))

    td = tempfile.mkdtemp(prefix="tts_sync_")
    try:
        for i, blk in enumerate(semantic_blocks):
            if should_stop():
                return False

            start_ms = _ms_from_seconds(blk.get("start", 0.0))
            end_ms   = _ms_from_seconds(blk.get("end", 0.0))
            base_target = max(0, end_ms - start_ms)

            raw_text = (translations[i].strip() if i < len(translations) else "")
            clean = _clean_text(raw_text)

            # догоняем до начала окна (учитывая SLACK)
            gap = start_ms - cursor_ms
            if gap > 0:
                add = max(0, gap - JOIN_SLACK_MS)
                if add > 0:
                    pieces.append(AudioSegment.silent(duration=add))
                    cursor_ms += add

            # пустой/пунктуационный или сверхкороткий блок — тишина
            if base_target <= 60 or _only_punct_or_empty(clean):
                if base_target > 0:
                    pieces.append(AudioSegment.silent(duration=base_target))
                    cursor_ms += base_target
                continue

            # --- Текущая целевая длительность с учётом ранее занятых мс ---
            target_ms = max(60, base_target - borrowed_from_prev[i])

            # --- Безопасный «перелив», если не помещаемся ---
            deficit_now = max(0, need_ms_est[i] - target_ms)
            if deficit_now > 0 and (i + 1) < n:
                # Оценка «реально безопасного» профицита у следующего окна:
                base_next = win_ms[i + 1]
                est_next  = need_ms_est[i + 1]

                # уже занято будущими «переливами»
                already_borrowed = borrowed_from_prev[i + 1]

                # сколько надо оставить у следующего минимум:
                min_keep_for_next = max(MIN_BLOCK_FLOOR_MS, est_next + SAFE_HEADROOM_MS)

                # реальный профицит следующего окна
                surplus_next = max(0, base_next - already_borrowed - min_keep_for_next)

                if surplus_next > 0:
                    # ограничить долей и абсолютным лимитом
                    frac_cap = int(surplus_next * BORROW_FRACTION_NEXT)
                    can_borrow = int(min(surplus_next, frac_cap, BORROW_MAX_NEXT_MS))
                    if can_borrow > 0:
                        take = min(deficit_now, can_borrow)
                        target_ms += take
                        borrowed_from_prev[i + 1] += take
                        log(f"[SpillSafe] {i+1}->{i+2}: заняли {take} мс (остаток у след. окна ≥ его потребности + {SAFE_HEADROOM_MS} мс)")
                    else:
                        log(f"[SpillDenied] {i+1}->{i+2}: перелив отклонён (лимиты BORROW/FRAC/ABS)")
                else:
                    log(f"[SpillDenied] {i+1}->{i+2}: перелив отклонён (следующее окно стало бы слишком тесным)")

            # --- СИНТЕЗ ---
            seg_path = os.path.join(td, f"tts_{i:05d}.wav")
            log(f"[{(tts_engine or '').split(' ')[0]}] [{i+1}/{n}] {_safe_preview(clean)}")

            synthesized_ok = False
            try:
                eng = (tts_engine or "").upper()
                if "XTTS" in eng:
                    if not xtts_ref_audio_path or not os.path.isfile(xtts_ref_audio_path):
                        raise RuntimeError("XTTS требует ref_wav (образец голоса).")
                    _speak_xtts(clean, seg_path, xtts_ref_audio_path, log, download_progress_callback)
                    synthesized_ok = True

                elif "SILERO" in eng:
                    _speak_silero(clean, seg_path, silero_speaker, log)
                    synthesized_ok = True

                else:
                    _speak_edge(clean, seg_path, log)
                    synthesized_ok = True

            except Exception as e:
                if "EDGE" in (tts_engine or "").upper() and bool(EDGE_TTS_FAILOVER_TO_SILERO):
                    log(f"  > [Edge→Silero] Edge не удалось: {e}")
                    try:
                        _speak_silero(clean, seg_path, silero_speaker, log)
                        synthesized_ok = True
                    except Exception as e2:
                        log(f"  > [Silero] тоже не получилось: {e2}")
                        globals()["_silero_blocked"] = True  # больше не пытаться
                else:
                    log(f"  > [TTS] синтез не удался: {e}")

            if not synthesized_ok or not os.path.exists(seg_path) or os.path.getsize(seg_path) == 0:
                pieces.append(AudioSegment.silent(duration=target_ms))
                cursor_ms += target_ms
                continue

            seg = _ensure_48k_stereo(AudioSegment.from_wav(seg_path))

            # --- Подсказки пауз (если доступны) ---
            punctuation_ms: Optional[List[int]] = None
            try:
                punctuation_ms = get_punctuation_positions_ms(
                    audio_wav=seg_path, text=clean, lang=lang_for_alignment, log=log
                )
            except Exception as e:
                log(f"[Aligner] Подсказки пунктуации недоступны: {e}")
                punctuation_ms = None

            # --- Точная подгонка в окно ---
            try:
                fitted = fit_to_window(
                    seg,
                    target_ms=target_ms,
                    allow_slowdown=bool(TIME_STRETCH_ALLOW_SLOWDOWN),
                    backend=(TIME_STRETCH_BACKEND or "auto"),
                    punctuation_positions_ms=punctuation_ms,  # алиас в timefit поддерживается
                    log=log,
                )
            except Exception as e:
                log(f"[Timefit] Ошибка, простой пад/трим: {e}")
                fitted = _pad_or_trim(seg, target_ms)

            # страховка длины (+SLACK), фейды
            fitted = _pad_or_trim(_ensure_48k_stereo(fitted), target_ms + JOIN_SLACK_MS)
            fade_ms = max(6, min(14, target_ms // 10 if target_ms > 0 else 8))
            if fade_ms > 0:
                try:
                    fitted = fitted.fade_in(fade_ms).fade_out(fade_ms)
                except Exception:
                    pass

            # склейка
            if pieces and (start_ms - cursor_ms) <= 2:
                cf = max(10, min(22, target_ms // 10))
                if len(pieces[-1]) >= cf and len(fitted) >= cf:
                    pieces[-1] = pieces[-1].append(fitted, crossfade=cf)
                else:
                    pieces[-1] += fitted
            else:
                if cursor_ms < start_ms:
                    add = max(0, (start_ms - cursor_ms) - JOIN_SLACK_MS)
                    if add > 0:
                        pieces.append(AudioSegment.silent(duration=add))
                        cursor_ms += add
                pieces.append(fitted)

            cursor_ms += len(fitted)

        if not pieces:
            log("[TTS] Пустой список сегментов.")
            return False

        # ---------- Сборка и финальный трим ----------
        log("[TTS] Сборка итоговой дорожки...")
        final = _ensure_48k_stereo(pieces[0])
        for s in pieces[1:]:
            final += _ensure_48k_stereo(s)

        desired_len = max(last_end_ms, 0) + JOIN_SLACK_MS
        if desired_len > 0 and len(final) > desired_len:
            final = final[:desired_len]

        Path(wav_out).parent.mkdir(parents=True, exist_ok=True)
        final.export(wav_out, format="wav", parameters=["-ar", "48000", "-ac", "2"])
        return True

    finally:
        shutil.rmtree(td, ignore_errors=True)

# ============================ Быстрый синтез ============================

def synth_tts(text: str, out_wav: str, log: Callable[[str], None]):
    """
    Быстрый синтез без таймингов (для отладки).
    По умолчанию — Edge, Silero/XTTS только по явному выбору и если доступны.
    """
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    clean = (text or "").replace("ˈ", "").replace("+", "")
    backend = (TTS_BACKEND or "edge").lower()

    try:
        if backend == "edge":
            _speak_edge(clean, out_wav, log); return
        if backend == "silero":
            _speak_silero(clean, out_wav, speaker="baya", log=log); return
        if backend == "xtts":
            raise RuntimeError("Для XTTS используйте universal_tts_sync (нужен ref_wav).")
        _speak_edge(clean, out_wav, log)
    except Exception as e:
        log(f"[synth_tts] выбранный бэкенд ({backend}) недоступен: {e}. Пробуем Edge.")
        _speak_edge(clean, out_wav, log)
