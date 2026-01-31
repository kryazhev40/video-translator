# aligner.py — forced alignment → позиции пунктуации (мс) для timefit
# v2: Теперь возвращает список [(pos_ms, punct_char), ...] для взвешенных пауз в timefit
#     + поддержка CFG.MFA_BIN
#     + аккуратные dedupe/кламп, единый хелпер длительности, мелкие оптимизации
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from pydub import AudioSegment, silence

# ---------- безопасный доступ к config.py (со значениями по умолчанию) ----------
def _cfg(name: str, default):
    try:
        from config import __dict__ as _C
        return _C.get(name, default)
    except Exception:
        return default


ENABLE_FORCED_ALIGNMENT = bool(_cfg("ENABLE_FORCED_ALIGNMENT", True))
# auto | whisperx | mfa | off
FORCED_ALIGNMENT_BACKEND = str(_cfg("FORCED_ALIGNMENT_BACKEND", "auto")).lower()

# WhisperX
WHISPERX_MODEL = str(_cfg("WHISPERX_MODEL", "large-v3"))             # совместимость (не используется здесь)
WHISPERX_COMPUTE_TYPE = str(_cfg("WHISPERX_COMPUTE_TYPE", "float16")) # совместимость (не используется здесь)
WHISPERX_DEVICE = str(_cfg("WHISPERX_DEVICE", "auto")).lower()        # auto|cuda|cpu|mps

# MFA
MFA_BIN = str(_cfg("MFA_BIN", shutil.which("mfa") or "mfa"))
MFA_DICTIONARY_PATH = str(_cfg("MFA_DICTIONARY_PATH", r""))
MFA_ACOUSTIC_MODEL_PATH = str(_cfg("MFA_ACOUSTIC_MODEL_PATH", r""))
MFA_TIMEOUT_SEC = int(_cfg("MFA_TIMEOUT_SEC", 600))

# знаки препинания, под которые будем распределять паузы
# дефисы внутри слов исключаем; длинные/короткие тире учитываем ТОЛЬКО если далее пробел (граница фразы)
# ВАЖНО: делаем группу захвата, чтобы вернуть конкретный знак (для весов в timefit)
_PUNCT_RE = re.compile(r"([,.;:!?…]|[—–](?=\s))", re.UNICODE)


def _which(bin_name_or_path: str) -> Optional[str]:
    """shutil.which + поддержка явного пути из конфигурации."""
    try:
        p = bin_name_or_path.strip()
        if not p:
            return None
        # абсолютный/относительный путь
        if os.path.sep in p or (os.name == "nt" and ":" in p):
            return p if os.path.isfile(p) else None
        return shutil.which(p)
    except Exception:
        return None


def _wav_duration_ms(wav_path: str) -> int:
    try:
        return int(round(AudioSegment.from_wav(wav_path).duration_seconds * 1000))
    except Exception:
        return 0


# =========================== WhisperX backend ===========================

# Кэш модели выравнивания: {(lang, device): ((align_model, metadata), device)}
_ALIGN_CACHE: dict[tuple[str, str], tuple[tuple[object, object], str]] = {}


def _pick_device() -> str:
    """Выбор устройства с учётом WHISPERX_DEVICE и доступности."""
    try:
        import torch  # type: ignore
    except Exception:
        return "cpu"

    if WHISPERX_DEVICE == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if WHISPERX_DEVICE == "mps":
        return "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
    if WHISPERX_DEVICE == "cpu":
        return "cpu"
    # auto
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _get_align_model(lang: str, log: Callable[[str], None]):
    """Ленивая загрузка и кэширование модели выравнивания WhisperX."""
    try:
        import whisperx  # type: ignore
    except Exception as e:
        raise RuntimeError(f"WhisperX недоступен: {e}")

    device = _pick_device()
    key = ((lang or "ru").lower(), device)
    if key not in _ALIGN_CACHE:
        align_model, metadata = whisperx.load_align_model(language_code=key[0], device=device)
        _ALIGN_CACHE[key] = ((align_model, metadata), device)
        log(f"[Aligner][WhisperX] Загружена модель выравнивания lang={key[0]} device={device}")
    (align_model, metadata), device = _ALIGN_CACHE[key]
    return align_model, metadata, device


def _whisperx_punct_positions_ms(
    audio_wav: str,
    text: str,
    lang: str,
    log: Callable[[str], None]
) -> Optional[List[Tuple[int, str]]]:
    """Получить позиции пунктуации как «концы ближайших слов» через WhisperX (без загрузки ASR).
    Возвращает список пар (позиция_мс, знак).
    """
    try:
        import whisperx  # type: ignore
    except Exception as e:
        log(f"[Aligner] WhisperX недоступен: {e} — SKIP.")
        return None

    try:
        # аудио и сегмент «одним блоком» на всю длительность
        audio = whisperx.load_audio(audio_wav)
        dur_ms = _wav_duration_ms(audio_wav)
        if dur_ms <= 0:
            return None
        segments = [{"text": text or "", "start": 0.0, "end": max(0.001, dur_ms / 1000.0)}]

        align_model, metadata, device = _get_align_model(lang, log)
        try:
            result_aligned = whisperx.align(
                segments, align_model, metadata, audio, device, return_char_alignments=False
            )
        except TypeError:
            # старые версии whisperx не знают про return_char_alignments
            result_aligned = whisperx.align(segments, align_model, metadata, audio, device)

        word_segments = result_aligned.get("word_segments") or []
        if not word_segments:
            return None

        # список времён концов слов (мс)
        words_end_ms: List[int] = []
        for w in word_segments:
            try:
                we = w.get("end", None)
                if we is None:
                    continue
                words_end_ms.append(int(max(0.0, float(we) * 1000.0)))
            except Exception:
                continue

        if not words_end_ms:
            return None

        if not text:
            return []

        # Маппим каждую пунктуацию на ближайший конец слова по доле строки
        pairs: List[Tuple[int, str]] = []
        for m in _PUNCT_RE.finditer(text):
            frac = m.start() / max(1, len(text))
            idx = int(round(frac * (len(words_end_ms) - 1)))
            idx = max(0, min(len(words_end_ms) - 1, idx))
            pos = words_end_ms[idx]
            pairs.append((max(0, min(dur_ms - 1, pos)), m.group(1)))

        # dedupe по (pos, char) и сортировка по позиции
        pairs = sorted(set(pairs), key=lambda t: t[0])
        return pairs
    except Exception as e:
        log(f"[Aligner][WhisperX] Ошибка выравнивания: {e}")
        return None


# =========================== MFA helpers ===========================

def _normalize_transcript_for_mfa(text: str) -> str:
    """
    MFA ожидает чистые токены; удалим пунктуацию и приведём множественные пробелы.
    """
    t = re.sub(r"[^\w\sёЁа-яА-Я-]", " ", text or "", flags=re.UNICODE)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def _parse_textgrid_word_ends_ms(textgrid_path: str) -> List[int]:
    """
    Простой парсер Praat TextGrid: берём tier 'words'/'word'/'Words' и собираем xmax для непустых токенов.
    """
    try:
        data = Path(textgrid_path).read_text(encoding="utf-8", errors="ignore")
    except Exception:
        data = Path(textgrid_path).read_text(encoding="latin-1", errors="ignore")

    tier_pattern = re.compile(
        r'item \[\d+\]:\s*class = "IntervalTier"\s*name = "(words?|Words?)"\s*intervals: size = \d+(.+?)(?=item \[\d+\]:|$)',
        re.DOTALL
    )
    m = tier_pattern.search(data)
    if not m:
        tier_pattern_any = re.compile(
            r'item \[\d+\]:\s*class = "IntervalTier"\s*name = ".*?"\s*intervals: size = \d+(.+?)(?=item \[\d+\]:|$)',
            re.DOTALL
        )
        m = tier_pattern_any.search(data)
        if not m:
            return []

    block = m.group(1)
    interval_re = re.compile(
        r"intervals \[\d+\]:\s*xmin = ([\d\.]+)\s*xmax = ([\d\.]+)\s*text = \"(.*?)\"",
        re.DOTALL
    )
    ends: List[int] = []
    for xm in interval_re.finditer(block):
        xmax = float(xm.group(2))
        txt = (xm.group(3) or "").strip().strip('"').strip()
        if not txt or txt.lower() in {"", "sp", "sil", "<eps>"}:
            continue
        ends.append(int(round(xmax * 1000.0)))
    return ends


def _parse_json_word_ends_ms(json_path: str) -> List[int]:
    """
    MFA >= 2.2 умеет --output_format json: соберём окончания слов из JSON.
    Ожидаемые ключи: words -> [{ "case": "success"|"not-found", "end": float, ... }]
    """
    with open(json_path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    ends: List[int] = []

    words = obj.get("words")
    if isinstance(words, list):
        for w in words:
            if not isinstance(w, dict):
                continue
            if w.get("case") == "not-found":
                continue
            if "end" in w:
                try:
                    ends.append(int(round(float(w["end"]) * 1000.0)))
                except Exception:
                    pass

    if not ends and isinstance(obj, dict):
        for _, v in obj.items():
            if isinstance(v, list):
                for it in v:
                    if isinstance(it, dict) and "end" in it:
                        try:
                            ends.append(int(round(float(it["end"]) * 1000.0)))
                        except Exception:
                            pass

    return sorted(set(ends))


def _run_mfa_align(
    corpus_dir: str,
    dict_path: str,
    am_path: str,
    out_dir: str,
    log: Callable[[str], None],
    *,
    prefer_json: bool = True,
    timeout_sec: int = 600,
    mfa_bin: str = MFA_BIN,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Запускает mfa align на corpus_dir.
    Возвращает кортеж (json_file, textgrid_file) — хотя бы один должен быть создан.
    """
    import subprocess

    mfa_exec = _which(mfa_bin) or _which("mfa")
    if not mfa_exec:
        raise RuntimeError("Не найден исполняемый файл 'mfa' (проверьте CFG.MFA_BIN/ PATH).")

    os.makedirs(out_dir, exist_ok=True)

    json_created = None
    tg_created = None

    base_cmd = [mfa_exec, "align", corpus_dir, dict_path, am_path, out_dir, "--clean", "--overwrite"]

    # 1) попытка с JSON
    if prefer_json:
        cmd = base_cmd + ["--output_format", "json"]
        log(f"[Aligner][MFA] Запуск: {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_sec,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.CalledProcessError as e:
            log(f"[Aligner][MFA] JSON-вывод недоступен/ошибка: {e.stderr.decode('utf-8', errors='ignore')[:600]}")
        except subprocess.TimeoutExpired:
            raise RuntimeError("MFA align timeout (json).")

        for p in Path(out_dir).glob("*.json"):
            json_created = str(p)
            break

    # 2) если JSON нет — делаем TextGrid
    if not json_created:
        cmd = base_cmd
        log(f"[Aligner][MFA] Запуск (TextGrid): {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_sec,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"MFA align failed: {e.stderr.decode('utf-8', errors='ignore')[:800]}")
        except subprocess.TimeoutExpired:
            raise RuntimeError("MFA align timeout (TextGrid).")

        for p in Path(out_dir).glob("*.TextGrid"):
            tg_created = str(p)
            break

    return json_created, tg_created


# =========================== MFA backend ===========================

def _mfa_punct_positions_ms(
    audio_wav: str,
    text: str,
    lang: str,
    log: Callable[[str], None]
) -> Optional[List[Tuple[int, str]]]:
    """
    Интеграция с MFA CLI:
      1) Готовим временный корпус: <basename>.wav + <basename>.lab (UTF-8)
      2) Вызываем mfa align <corpus> <dict> <model> <out> (json при наличии, иначе TextGrid)
      3) Парсим времена концов слов и маппим знаки препинания → ближайшие концовки слов (возвращаем (pos_ms, char)).
    """
    if not _which(MFA_BIN) and not _which("mfa"):
        log("[Aligner] MFA CLI не найден — SKIP.")
        return None
    if not (MFA_DICTIONARY_PATH and MFA_ACOUSTIC_MODEL_PATH and
            os.path.exists(MFA_DICTIONARY_PATH) and os.path.exists(MFA_ACOUSTIC_MODEL_PATH)):
        log("[Aligner] MFA ресурсы не настроены (словарь/модель) — SKIP.")
        return None

    td = tempfile.mkdtemp(prefix="mfa_corpus_")
    outd = tempfile.mkdtemp(prefix="mfa_out_")
    try:
        src_wav = Path(audio_wav)
        if not src_wav.exists():
            log("[Aligner] MFA: входной WAV не найден.")
            return None

        base = src_wav.stem
        wav_dst = Path(td) / f"{base}.wav"
        lab_dst = Path(td) / f"{base}.lab"

        shutil.copyfile(src_wav, wav_dst)

        clean_text = _normalize_transcript_for_mfa(text or "")
        lab_dst.write_text(clean_text, encoding="utf-8")

        json_file, tg_file = _run_mfa_align(
            corpus_dir=td,
            dict_path=MFA_DICTIONARY_PATH,
            am_path=MFA_ACOUSTIC_MODEL_PATH,
            out_dir=outd,
            log=log,
            prefer_json=True,
            timeout_sec=MFA_TIMEOUT_SEC,
            mfa_bin=MFA_BIN,
        )

        ends_ms: List[int] = []
        if json_file:
            ends_ms = _parse_json_word_ends_ms(json_file)
        if not ends_ms and tg_file:
            ends_ms = _parse_textgrid_word_ends_ms(tg_file)

        if not ends_ms:
            log("[Aligner][MFA] Не удалось извлечь окончания слов.")
            return None

        puncts = list(_PUNCT_RE.finditer(text or ""))
        if not puncts:
            return []

        dur = _wav_duration_ms(audio_wav)
        pairs: List[Tuple[int, str]] = []
        for m in puncts:
            frac = m.start() / max(1, len(text))
            idx = int(round(frac * (len(ends_ms) - 1)))
            idx = max(0, min(len(ends_ms) - 1, idx))
            pos = ends_ms[idx]
            pairs.append((max(0, min(dur - 1, pos)), m.group(1)))

        return sorted(set(pairs), key=lambda t: t[0])

    except Exception as e:
        log(f"[Aligner][MFA] Ошибка: {e}")
        return None
    finally:
        shutil.rmtree(td, ignore_errors=True)
        shutil.rmtree(outd, ignore_errors=True)


# =========================== Эвристический фолбэк ===========================

def _heuristic_punct_positions_ms(audio_wav: str, text: str, log: Callable[[str], None]) -> List[Tuple[int, str]]:
    """
    Привязываем пунктуацию к ближайшим центрам VAD-пауз.
    Если пауз нет — распределяем по доле строки по длительности сегмента.
    Возвращаем пары (позиция_мс, знак).
    """
    a = AudioSegment.from_wav(audio_wav)
    dur = len(a)

    punct_matches = list(_PUNCT_RE.finditer(text or ""))
    if not punct_matches:
        return []

    try:
        thresh = int(a.dBFS - 26)
    except Exception:
        thresh = -50

    nonsil = silence.detect_nonsilent(a, min_silence_len=80, silence_thresh=thresh)
    sil_spans: List[Tuple[int, int]] = []
    cur = 0
    for s, e in nonsil:
        if s > cur:
            sil_spans.append((cur, s))
        cur = e
    if cur < dur:
        sil_spans.append((cur, dur))

    centers = [(s + e) // 2 for (s, e) in sil_spans if (e - s) >= 60]

    pairs: List[Tuple[int, str]] = []

    if not centers:
        # fallback: пропорционально длине
        for m in punct_matches:
            frac = m.start() / max(1, len(text))
            pos = int(round(dur * frac))
            pairs.append((max(0, min(dur - 1, pos)), m.group(1)))
        return sorted(set(pairs), key=lambda t: t[0])

    for m in punct_matches:
        frac = m.start() / max(1, len(text))
        pos_guess = int(round(frac * (dur - 1)))
        near = min(centers, key=lambda c: abs(c - pos_guess))
        pairs.append((max(0, min(dur - 1, near)), m.group(1)))

    return sorted(set(pairs), key=lambda t: t[0])


# =========================== Public API ===========================

def get_punctuation_positions_ms(
    audio_wav: str,
    text: str,
    *,
    lang: str = "ru",
    log: Callable[[str], None] = print
) -> Optional[List[Tuple[int, str]]]:
    """
    Возвращает отсортированный список позиций (мс) с типом знака препинания: [(pos_ms, char), ...].
    None → подсказок нет (отключено/ошибка), [] → явно не нашли хороших мест.
    Приоритет: WhisperX → MFA → эвристика.

    Совместимость: timefit.fit_to_window умеет принимать как int, так и (pos, char).
    """
    if not ENABLE_FORCED_ALIGNMENT or FORCED_ALIGNMENT_BACKEND == "off":
        return None

    try:
        # быстрая проверка доступности wav
        _ = _wav_duration_ms(audio_wav)
        if _ <= 0:
            log("[Aligner] Не удалось определить длительность WAV (возможно, файл повреждён).")
            return None
    except Exception as e:
        log(f"[Aligner] Не удалось открыть WAV: {e}")
        return None

    backend = (FORCED_ALIGNMENT_BACKEND or "auto").lower()

    # WhisperX
    if backend in ("auto", "whisperx"):
        res = _whisperx_punct_positions_ms(audio_wav, text or "", lang, log)
        if res is not None:
            return res
        if backend == "whisperx":
            return None  # принудительно

    # MFA
    if backend in ("auto", "mfa"):
        res = _mfa_punct_positions_ms(audio_wav, text or "", lang, log)
        if res is not None:
            return res
        if backend == "mfa":
            return None  # принудительно

    # эвристический фолбэк
    return _heuristic_punct_positions_ms(audio_wav, text or "", log)
