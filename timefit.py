# timefit.py — минималистичная подгонка сегмента в окно времени
# Полный переписанный вариант с улучшениями качества:
#  • «Умные» паузы по пунктуации с весами для разных знаков
#  • «Дышащее» удлинение хвоста: выбор наименее энергоёмкого участка
#  • Авто-выбор бэкенда тайм-стретча (rubberband/sonic/sox/ffmpeg atempo)
#  • Цепочки atempo для больших коэффициентов (FFmpeg)
#  • Мягкие фейды и безопасные склейки
from __future__ import annotations
import os
import math
import shutil
import tempfile
import subprocess
from typing import Callable, Iterable, List, Optional, Tuple, Union

from pydub import AudioSegment

import config as CFG

# ============================ локальные дефолты ============================
_EXT_TIMEOUT = int(getattr(CFG, "EXT_TOOL_TIMEOUT", 180))

_RB_BIN    = getattr(CFG, "RUBBERBAND_BIN", "rubberband")
_SOX_BIN   = getattr(CFG, "SOX_BIN", "sox")
_SONIC_BIN = getattr(CFG, "SONIC_BIN", "sonic")
_RB_MODE   = getattr(CFG, "RUBBERBAND_MODE", "r2")  # r2 | r3
_RB_EXTRA  = getattr(CFG, "RUBBERBAND_EXTRA_ARGS", "")

# Бюджет «тишины» на пунктуацию: доля от недостающих миллисекунд
_PUNCT_RATIO       = float(getattr(CFG, "PUNCT_FILL_BUDGET_RATIO", 0.7))
# Верхний лимит на одну паузу по пунктуации
_PUNCT_SINGLE_MAX  = int(getattr(CFG, "PUNCT_SINGLE_MAX_ADD_MS", 220))
# Веса по знакам (чем больше, тем длиннее пауза)
_PUNCT_WEIGHTS = {
    ".": 1.00, "!": 1.00, "?": 1.00, "…": 1.00,
    ";": 0.70, ":": 0.70,
    ",": 0.45
}

# Параметры «по вкусу» для фейдов
_FADE_MIN_MS   = int(getattr(CFG, "TIMEFIT_FADE_MIN_MS", 5))
_FADE_MAX_MS   = int(getattr(CFG, "TIMEFIT_FADE_MAX_MS", 12))
_FADE_DIVISOR  = int(getattr(CFG, "TIMEFIT_FADE_DIVISOR", 12))  # target_ms//divisor

# Для «дышащего» хвоста
_TAIL_SEARCH_MS   = int(getattr(CFG, "TIMEFIT_TAIL_SEARCH_MS", 1200))  # где ищем окно
_TAIL_MIN_MS      = int(getattr(CFG, "TIMEFIT_TAIL_MIN_MS", 60))
_TAIL_MAX_MS      = int(getattr(CFG, "TIMEFIT_TAIL_MAX_MS", 160))
_TAIL_XFADE_MAX   = int(getattr(CFG, "TIMEFIT_TAIL_XFADE_MAX_MS", 10))

# Ограничение максимального ускорения для очень коротких окон (качественный предел)
_FAST_STRETCH_SHORT_MAX_TARGET_MS = int(getattr(CFG, "FAST_STRETCH_SHORT_MAX_TARGET_MS", 8000))
_FAST_STRETCH_SHORT_MAX_TEMPO     = float(getattr(CFG, "FAST_STRETCH_SHORT_MAX_TEMPO", 1.35))
_FAST_STRETCH_LONG_MAX_TEMPO      = float(getattr(CFG, "FAST_STRETCH_LONG_MAX_TEMPO", 1.60))

# ================================ helpers =================================
def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))

def _ensure_48k_stereo(a: AudioSegment) -> AudioSegment:
    if a.frame_rate != 48000:
        a = a.set_frame_rate(48000)
    if a.channels != 2:
        a = a.set_channels(2)
    return a

def _pad_or_trim(a: AudioSegment, target_ms: int) -> AudioSegment:
    target_ms = max(0, int(target_ms))
    if len(a) < target_ms:
        return a + AudioSegment.silent(duration=target_ms - len(a))
    if len(a) > target_ms:
        return a[:target_ms]
    return a

def _run_ffmpeg(args: List[str], timeout: int = _EXT_TIMEOUT) -> None:
    subprocess.run(
        [CFG.FFMPEG_PATH] + args,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=timeout,
    )

def _to_wav_48k_stereo(inp: str, outp: str) -> None:
    _run_ffmpeg(["-y", "-i", inp, "-ar", "48000", "-ac", "2", outp], timeout=_EXT_TIMEOUT)

def _bin_exists(path_or_name: str) -> bool:
    if os.path.isabs(path_or_name):
        return os.path.isfile(path_or_name)
    return shutil.which(path_or_name) is not None

def _fade_len_for(target_ms: int) -> int:
    return int(_clamp(target_ms // max(1, _FADE_DIVISOR), _FADE_MIN_MS, _FADE_MAX_MS))

# ===================== удлинение хвоста (low-RMS выбор) ====================
def _pick_low_rms_tail(seg: AudioSegment, win_ms: int) -> AudioSegment:
    """
    Выбираем участок хвоста с минимальной энергией (RMS) в пределах _TAIL_SEARCH_MS,
    чтобы удлинение звучало естественно (выдох/тишина).
    """
    cur = len(seg)
    if cur <= 0 or win_ms <= 0:
        return seg[-max(1, win_ms):]

    search_ms = min(cur, max(win_ms, _TAIL_SEARCH_MS))
    search = seg[-search_ms:]
    step = max(10, win_ms // 4)

    best_off, best_rms = 0, 10**12
    for off in range(0, max(1, len(search) - win_ms), step):
        sl = search[off:off + win_ms]
        rms = sl.rms or 0
        if rms < best_rms:
            best_rms = rms
            best_off = off

    tail = search[best_off:best_off + win_ms]
    if len(tail) <= 0:
        tail = seg[-win_ms:]
    return tail

def _extend_tail_to_target(seg: AudioSegment, target_len_ms: int, log: Callable[[str], None]) -> AudioSegment:
    """
    Аккуратно дотягиваем сегмент до target_len_ms:
      • выбираем «тихий» хвост;
      • многократно склеиваем его с кроссфейдом;
      • финальный fade_out на добавке + общий пад/трим.
    """
    cur = len(seg)
    if target_len_ms <= 0 or cur >= target_len_ms:
        return seg

    missing = target_len_ms - cur
    if missing <= 0:
        return seg
    if cur < 40 or missing <= 40:
        return _pad_or_trim(seg, target_len_ms)

    loop_len = int(_clamp(min(cur // 4, _TAIL_MAX_MS), _TAIL_MIN_MS, _TAIL_MAX_MS))
    loop_len = min(loop_len, cur)
    tail = _pick_low_rms_tail(seg, loop_len)
    if len(tail) == 0:
        return _pad_or_trim(seg, target_len_ms)

    xfade_ms = min(_TAIL_XFADE_MAX, loop_len // 3, cur // 4, missing // 4)

    add = tail
    while len(add) < missing:
        current_xfade = min(xfade_ms, len(add), len(tail)) if xfade_ms > 0 else 0
        add = add.append(tail, crossfade=current_xfade)

    add = add[:missing]
    try:
        add = add.fade_out(int(_clamp(loop_len // 3, 6, 18)))
    except Exception:
        pass

    final_xfade = xfade_ms if xfade_ms > 0 and len(seg) >= xfade_ms and len(add) >= xfade_ms else 0
    out = seg.append(add, crossfade=final_xfade) if final_xfade > 0 else seg + add
    return _pad_or_trim(out, target_len_ms)

# ====================== «умные» паузы по пунктуации =======================
_PunctItem = Union[int, Tuple[int, str]]

def _normalize_punct_positions(
    punct_positions_ms: Optional[Iterable[_PunctItem]],
    seg_len: int
) -> List[Tuple[int, float]]:
    """
    Приводим вход к списку (pos_ms, weight).
    Допускаем:
      • int (только позиция) → вес как у запятой;
      • (pos, char) → вес по _PUNCT_WEIGHTS.
    """
    out: List[Tuple[int, float]] = []
    if not punct_positions_ms:
        return out
    for p in punct_positions_ms:
        if p is None:
            continue
        if isinstance(p, (tuple, list)) and len(p) == 2:
            pos, ch = int(p[0]), str(p[1])
            w = float(_PUNCT_WEIGHTS.get(ch, _PUNCT_WEIGHTS.get(",", 0.45)))
        else:
            pos = int(p)  # type: ignore[arg-type]
            w = float(_PUNCT_WEIGHTS.get(",", 0.45))
        pos = int(_clamp(pos, 0, seg_len))
        out.append((pos, w))
    # сортируем и убираем дубликаты позиций (оставляем наибольший вес)
    merged: List[Tuple[int, float]] = []
    last_pos = None
    best_w = 0.0
    for pos, w in sorted(out, key=lambda x: x[0]):
        if last_pos is None or pos != last_pos:
            if last_pos is not None:
                merged.append((last_pos, best_w))
            last_pos, best_w = pos, w
        else:
            best_w = max(best_w, w)
    if last_pos is not None:
        merged.append((last_pos, best_w))
    return merged

def _insert_smart_pauses(
    seg: AudioSegment,
    missing_ms: int,
    punct_positions_ms: Optional[Iterable[_PunctItem]],
    log: Callable[[str], None],
) -> AudioSegment:
    if missing_ms <= 0:
        return seg

    pts_w = _normalize_punct_positions(punct_positions_ms, len(seg))
    if not pts_w:
        return seg

    max_fill = int(_PUNCT_RATIO * missing_ms)
    if max_fill <= 0:
        return seg

    total_w = sum(w for _, w in pts_w) or 1.0

    pieces: List[AudioSegment] = []
    cursor = 0
    filled = 0

    for pos, w in pts_w:
        if pos <= cursor:
            continue
        # основной фрагмент речи между курсором и пунктуацией
        pieces.append(seg[cursor:pos])
        # доля паузы по весу знака
        add_ms = min(_PUNCT_SINGLE_MAX, max(1, int(max_fill * (w / total_w))))
        pieces.append(AudioSegment.silent(duration=add_ms))
        filled += add_ms
        cursor = pos

    if cursor < len(seg):
        pieces.append(seg[cursor:])

    # склеиваем с небольшими crossfade
    out = pieces[0] if pieces else seg
    for s in pieces[1:]:
        cf = 8
        if len(out) >= cf and len(s) >= cf:
            out = out.append(s, crossfade=cf)
        else:
            out += s

    # если всё ещё не добрали до target, дотянем хвост
    need = missing_ms - (len(out) - len(seg))
    if need > 0:
        out = _extend_tail_to_target(out, len(out) + need, log)
    return out

# ============================ time-stretch backends =========================
def _ffmpeg_atempo_chain(rate: float) -> str:
    """
    Строим цепочку atempo (каждый фильтр 0.5–2.0) для больших коэффициентов.
    rate >= 1 → ускорение; rate < 1 → замедление.
    """
    if rate <= 0:
        rate = 1.0
    chain: List[float] = []
    if rate >= 1.0:
        # ускорение: дробим на множители <= 2.0
        while rate > 2.0:
            chain.append(2.0)
            rate /= 2.0
        chain.append(rate)
    else:
        # замедление (<1.0): дробим на множители >= 0.5
        while rate < 0.5:
            chain.append(0.5)
            rate /= 0.5
        chain.append(rate)
    return ",".join(f"atempo={x:.6f}" for x in chain if 0.5 <= x <= 2.0)

def _stretch_rubberband(in_wav: str, out_wav: str, rate: float, log: Callable[[str], None]) -> bool:
    if rate < 1.0 and not CFG.TIME_STRETCH_ALLOW_SLOWDOWN:
        return False
    if not _bin_exists(_RB_BIN):
        return False
    extra = _RB_EXTRA.strip().split() if _RB_EXTRA.strip() else []
    cmd = [
        _RB_BIN, "--tempo", f"{rate:.6f}",
        f"--{_RB_MODE}", "--no-audio-precision", *extra,
        in_wav, out_wav
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                       timeout=_EXT_TIMEOUT)
        return os.path.isfile(out_wav) and os.path.getsize(out_wav) > 0
    except Exception as e:
        log(f"[TimeFit][WARN] rubberband failed: {e}")
        return False

def _stretch_ffmpeg_atempo(in_wav: str, out_wav: str, rate: float, log: Callable[[str], None]) -> bool:
    """
    FFmpeg atempo: поддерживает 0.5–2.0. Для больших/меньших — строим цепочку.
    """
    if rate < 1.0 and not CFG.TIME_STRETCH_ALLOW_SLOWDOWN:
        return False
    try:
        chain = _ffmpeg_atempo_chain(rate)
        if not chain:
            return False
        _run_ffmpeg(["-y", "-i", in_wav, "-af", chain, "-ar", "48000", "-ac", "2", out_wav],
                    timeout=_EXT_TIMEOUT)
        return os.path.isfile(out_wav) and os.path.getsize(out_wav) > 0
    except Exception as e:
        log(f"[TimeFit][WARN] ffmpeg atempo failed: {e}")
        return False

def _stretch_sox_tempo(in_wav: str, out_wav: str, rate: float, log: Callable[[str], None]) -> bool:
    if rate < 1.0 and not CFG.TIME_STRETCH_ALLOW_SLOWDOWN:
        return False
    if not _bin_exists(_SOX_BIN):
        return False
    try:
        subprocess.run([_SOX_BIN, in_wav, out_wav, "tempo", f"{rate:.6f}"],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                       timeout=_EXT_TIMEOUT)
        _to_wav_48k_stereo(out_wav, out_wav)
        return os.path.isfile(out_wav) and os.path.getsize(out_wav) > 0
    except Exception as e:
        log(f"[TimeFit][WARN] sox tempo failed: {e}")
        return False

def _stretch_sonic(in_wav: str, out_wav: str, rate: float, log: Callable[[str], None]) -> bool:
    if rate < 1.0 and not CFG.TIME_STRETCH_ALLOW_SLOWDOWN:
        return False
    if not _bin_exists(_SONIC_BIN):
        return False
    for args in (
        [_SONIC_BIN, "-t", f"{rate:.6f}", in_wav, out_wav],
        [_SONIC_BIN, "-r", f"{rate:.6f}", in_wav, out_wav],
    ):
        try:
            subprocess.run(args, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                           timeout=_EXT_TIMEOUT)
            _to_wav_48k_stereo(out_wav, out_wav)
            return os.path.isfile(out_wav) and os.path.getsize(out_wav) > 0
        except Exception:
            continue
    return False

def _stretch_with_backend(in_wav: str, out_wav: str, rate: float, backend: Optional[str], log: Callable[[str], None]) -> bool:
    b = (backend or "").lower().strip()
    if b == "rubberband": return _stretch_rubberband(in_wav, out_wav, rate, log)
    if b == "sox":        return _stretch_sox_tempo(in_wav, out_wav, rate, log)
    if b == "sonic":      return _stretch_sonic(in_wav, out_wav, rate, log)
    if b == "atempo" or not b: return _stretch_ffmpeg_atempo(in_wav, out_wav, rate, log)
    # неизвестный бэкенд — пробуем ffmpeg
    return _stretch_ffmpeg_atempo(in_wav, out_wav, rate, log)

def _stretch_auto(in_wav: str, out_wav: str, rate: float, log: Callable[[str], None]) -> bool:
    for b in ("rubberband", "sonic", "sox", "atempo"):
        if _stretch_with_backend(in_wav, out_wav, rate, b, log):
            return True
    return False

# ============================ публичная функция ============================
def fit_to_window(
    seg: AudioSegment,
    target_ms: int,
    *,
    backend: Optional[str] = None,
    allow_slowdown: Optional[bool] = None,
    punct_positions_ms: Optional[Iterable[_PunctItem]] = None,
    punctuation_positions_ms: Optional[Iterable[_PunctItem]] = None,  # алиас для совместимости с tts.py
    log: Callable[[str], None] = print,
) -> AudioSegment:
    """
    Подгоняет сегмент речи под заданное окно target_ms.
    Правила:
      • Если сегмент длиннее окна — ускоряем (кач. time-stretch).
        Для коротких окон ограничиваем максимум ускорения (снижение артефактов).
      • Если сегмент короче окна и замедлять нельзя — вставляем «умные» паузы
        по пунктуации (весовые) и при необходимости «удлиняем хвост».
      • Если замедление разрешено — используем качественный time-stretch < 1.0.
      • Всегда применяем мягкие фейды на краях результата.
    """
    # алиас параметра для обратной совместимости
    if punctuation_positions_ms is not None and punct_positions_ms is None:
        punct_positions_ms = punctuation_positions_ms

    seg = _ensure_48k_stereo(seg)
    target_ms = max(0, int(target_ms))
    if target_ms == 0:
        return AudioSegment.silent(duration=0).set_frame_rate(48000).set_channels(2)

    have = len(seg)
    if have == target_ms:
        return seg

    allow_slow = CFG.TIME_STRETCH_ALLOW_SLOWDOWN if allow_slowdown is None else bool(allow_slowdown)

    # --------------------------- длиннее окна → ускоряем ---------------------------
    if have > target_ms:
        # Жёстко резать сразу нельзя: сначала постараемся качественно ускорить
        # Ограничим максимальный темп для коротких окон: меньше артефактов.
        short = target_ms <= _FAST_STRETCH_SHORT_MAX_TARGET_MS
        max_tempo = _FAST_STRETCH_SHORT_MAX_TEMPO if short else _FAST_STRETCH_LONG_MAX_TEMPO

        # Стараемся укоротить не «до нуля», а до разумной границы (have / max_tempo)
        desired_len = max(target_ms, int(have / max_tempo))
        rate = max(1.0, have / max(1, desired_len))  # >= 1.0

        with tempfile.TemporaryDirectory(prefix="timefit_") as td:
            src = os.path.join(td, "in.wav")
            dst = os.path.join(td, "out.wav")
            seg.export(src, format="wav", parameters=["-ar", "48000", "-ac", "2"])

            preferred = (backend or "").lower().strip() or str(getattr(CFG, "TIME_STRETCH_BACKEND", "auto")).lower()
            ok = _stretch_auto(src, dst, rate, log) if preferred == "auto" \
                else (_stretch_with_backend(src, dst, rate, preferred, log) or _stretch_auto(src, dst, rate, log))

            if ok and os.path.isfile(dst):
                out = _ensure_48k_stereo(AudioSegment.from_wav(dst))
                out = _pad_or_trim(out, target_ms)
            else:
                log("[TimeFit][WARN] stretch failed → hard trim")
                out = _pad_or_trim(seg, target_ms)

        fade = _fade_len_for(target_ms)
        return out.fade_in(fade).fade_out(fade) if fade > 0 else out

    # --------------------------- короче окна ---------------------------
    missing = target_ms - have
    if not allow_slow:
        # Вставим «умные» паузы по пунктуации; остаток — удлиним хвост
        seg2 = _insert_smart_pauses(seg, missing_ms=missing, punct_positions_ms=punct_positions_ms, log=log) \
               if punct_positions_ms else seg
        if len(seg2) < target_ms:
            seg2 = _extend_tail_to_target(seg2, target_ms, log)
        seg2 = _pad_or_trim(seg2, target_ms)
        fade = _fade_len_for(target_ms)
        return seg2.fade_in(fade).fade_out(fade) if fade > 0 else seg2

    # Разрешено замедление → качественный time-stretch < 1.0
    rate = have / max(1, target_ms)  # < 1.0
    with tempfile.TemporaryDirectory(prefix="timefit_") as td:
        src = os.path.join(td, "in.wav")
        dst = os.path.join(td, "out.wav")
        seg.export(src, format="wav", parameters=["-ar", "48000", "-ac", "2"])
        preferred = (backend or "").lower().strip() or str(getattr(CFG, "TIME_STRETCH_BACKEND", "auto")).lower()
        ok = _stretch_auto(src, dst, rate, log) if preferred == "auto" \
            else (_stretch_with_backend(src, dst, rate, preferred, log) or _stretch_auto(src, dst, rate, log))
        out = _ensure_48k_stereo(AudioSegment.from_wav(dst)) if ok and os.path.isfile(dst) else _pad_or_trim(seg, target_ms)

    fade = _fade_len_for(target_ms)
    return out.fade_in(fade).fade_out(fade) if fade > 0 else out
