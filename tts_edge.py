# tts_edge.py — менеджер голосов Edge TTS (БЕЗ синтеза)
# Совместим с GUI: экспортирует refresh_voices и edge_voice_choices.
# Также доступны edge_all_voices, edge_list_voices, voice_label и др.
from __future__ import annotations

import asyncio
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

try:
    import edge_tts  # pip install edge-tts
except Exception as e:  # даём понятную ошибку при импорте
    raise RuntimeError(
        "Модуль 'edge-tts' не установлен. Установите: pip install edge-tts\n"
        f"Исходная ошибка: {e}"
    )

__all__ = [
    "refresh_voices",
    "edge_all_voices",
    "edge_list_voices",
    "edge_voice_choices",
    "voice_label",
    "list_locales",
    "list_by_language",
    "find_by_shortname",
    "find_by_label",
]

# --------------------------- внутренний кэш ---------------------------
_VOICES: List[Dict] = []
_VOICES_TS: float = 0.0
_REFRESH_LOCK = threading.Lock()
_MIN_REFRESH_INTERVAL = 60.0  # сек — антиспам

# Оффлайн-фолбэк (если сеть отвалится):
_STATIC_FALLBACK: List[Dict] = [
    {
        "Name": "Microsoft Server Speech Text to Speech Voice (ru-RU, SvetlanaNeural)",
        "ShortName": "ru-RU-SvetlanaNeural",
        "Locale": "ru-RU",
        "LocaleName": "Русский (Россия)",
        "VoiceType": "Neural",
        "Gender": "Female",
    },
    {
        "Name": "Microsoft Server Speech Text to Speech Voice (ru-RU, DmitryNeural)",
        "ShortName": "ru-RU-DmitryNeural",
        "Locale": "ru-RU",
        "LocaleName": "Русский (Россия)",
        "VoiceType": "Neural",
        "Gender": "Male",
    },
    {
        "Name": "Microsoft Server Speech Text to Speech Voice (ru-RU, DariyaNeural)",
        "ShortName": "ru-RU-DariyaNeural",
        "Locale": "ru-RU",
        "LocaleName": "Русский (Россия)",
        "VoiceType": "Neural",
        "Gender": "Female",
    },
]

# --------------------------- утилиты ---------------------------

def _run_async(coro):
    """Надёжный запуск корутин: если в главном потоке уже идёт event loop (Tk/Qt/Jupyter),
    исполняем в отдельном потоке, иначе — обычный asyncio.run()."""
    try:
        asyncio.get_running_loop()  # если не бросает — луп активен
        container = {"result": None, "error": None}

        def _worker():
            try:
                result = asyncio.run(coro)
                container["result"] = result
            except Exception as e:  # pragma: no cover
                container["error"] = e

        t = threading.Thread(target=_worker, daemon=True)
        t.start(); t.join()
        if container["error"] is not None:
            raise container["error"]
        return container["result"]
    except RuntimeError:
        return asyncio.run(coro)


def _normalize_gender(g: Optional[str]) -> Optional[str]:
    if not g:
        return None
    g = str(g).strip().lower()
    if g.startswith("f"):
        return "Female"
    if g.startswith("m"):
        return "Male"
    return None


def _is_neural(v: Dict) -> bool:
    vt = str(v.get("VoiceType", "") or "")
    sn = str(v.get("ShortName", "") or "")
    return vt.lower() == "neural" or sn.endswith("Neural")


def voice_label(v: Dict) -> str:
    """Человекочитаемый ярлык для комбобокса.
    Пример: "ru-RU-SvetlanaNeural — Female (Русский (Россия))"""
    sn = v.get("ShortName") or v.get("Name") or "<unknown>"
    gen = v.get("Gender") or "?"
    loc = v.get("LocaleName") or v.get("Locale") or "?"
    return f"{sn} — {gen} ({loc})"


def _lang_prefix(v: Dict) -> str:
    loc = (v.get("Locale") or "").strip()
    return loc.split("-")[0].lower() if loc else ""

# --------------------------- загрузка голосов ---------------------------

async def _fetch_voices_async() -> List[Dict]:
    # Попытка 1: через VoicesManager (быстрее и устойчивее)
    try:
        vm = await edge_tts.VoicesManager.create()
        voices = vm.voices
        if isinstance(voices, list) and voices:
            return voices
    except Exception:
        pass
    # Попытка 2: старое API
    try:
        voices = await edge_tts.list_voices()
        if isinstance(voices, list) and voices:
            return voices
    except Exception:
        pass
    # Фолбэк: статический набор
    return list(_STATIC_FALLBACK)


def refresh_voices(force: bool = False, log: Callable[[str], None] | None = None) -> None:
    """Обновляет кэш доступных голосов.
    force=True — игнорировать минимальный интервал между запросами."""
    global _VOICES, _VOICES_TS
    with _REFRESH_LOCK:
        now = time.time()
        if _VOICES and not force and (now - _VOICES_TS) < _MIN_REFRESH_INTERVAL:
            if log:
                log(f"[EdgeTTS] Пропуск обновления: {int(now - _VOICES_TS)}с назад уже обновляли.")
            return
        try:
            voices = _run_async(_fetch_voices_async()) or []
        except Exception as e:  # pragma: no cover
            voices = []
            if log:
                log(f"[EdgeTTS] Ошибка загрузки голосов: {e}")
        _VOICES = voices or list(_STATIC_FALLBACK)
        _VOICES_TS = now
        if log:
            log(f"[EdgeTTS] Голосов в кэше: {len(_VOICES)}")

# Алиас для обратной совместимости (если где-то вызывалось edge_refresh_voices)
edge_refresh_voices = refresh_voices

# --------------------------- публичные API ---------------------------

def edge_all_voices() -> List[Dict]:
    """Полный список голосов из кэша. Если кэш пуст — подгрузить."""
    global _VOICES
    if not _VOICES:
        refresh_voices(force=True)
    return list(_VOICES)


def edge_list_voices(
    *,
    lang_prefix: Optional[str] = None,   # "ru", "en", ...
    locale: Optional[str] = None,        # "ru-RU", "en-US", ...
    gender: Optional[str] = None,        # "Female" | "Male" | "f" | "m"
    contains: Optional[str] = None,      # подстрока в Name/ShortName/LocaleName
    neural_only: bool = True,
) -> List[Dict]:
    """Возвращает отфильтрованный список словарей-голосов Edge."""
    voices = edge_all_voices()

    g_norm = _normalize_gender(gender)
    q = (contains or "").strip().lower() or None
    loc_norm = (locale or "").strip().lower() or None
    lp = (lang_prefix or "").strip().lower() or None

    out: List[Dict] = []
    for v in voices:
        if neural_only and not _is_neural(v):
            continue
        if lp and _lang_prefix(v) != lp:
            continue
        if loc_norm and (str(v.get("Locale", "")).strip().lower() != loc_norm):
            continue
        if g_norm and (str(v.get("Gender", "")).strip().lower() != g_norm.lower()):
            continue
        if q:
            pool = " ".join(
                [
                    str(v.get("ShortName", "")),
                    str(v.get("Name", "")),
                    str(v.get("LocaleName", "")),
                    str(v.get("Locale", "")),
                ]
            ).lower()
            if q not in pool:
                continue
        out.append(v)

    # стабильная сортировка: по Locale, затем ShortName
    out.sort(key=lambda x: (str(x.get("Locale", "")), str(x.get("ShortName", ""))))
    return out


def edge_voice_choices(
    *,
    locale: Optional[str] = None,
    lang_prefix: Optional[str] = None,
    gender: Optional[str] = None,
    neural_only: bool = True,
) -> List[Tuple[str, str]]:
    """Удобные пары (ShortName, Label) для комбобокса.

    Примеры вызова:
        edge_voice_choices(locale="ru-RU")
        edge_voice_choices(lang_prefix="ru")
        edge_voice_choices(lang_prefix=None)  # все нейронные голоса
    """
    items = edge_list_voices(
        lang_prefix=lang_prefix,
        locale=locale,
        gender=gender,
        neural_only=neural_only,
    )
    return [(v.get("ShortName") or "", voice_label(v)) for v in items]


# --------------- вспомогательные функции навигации/поиска ---------------

def list_locales(neural_only: bool = True) -> List[str]:
    """Список доступных локалей (уникальных), отсортированный."""
    locs = {str(v.get("Locale", "")) for v in edge_list_voices(neural_only=neural_only)}
    return sorted(l for l in locs if l)


def list_by_language(lang_prefix: str, neural_only: bool = True) -> List[Dict]:
    return edge_list_voices(lang_prefix=lang_prefix, neural_only=neural_only)


def find_by_shortname(short_name: str) -> Optional[Dict]:
    sn = (short_name or "").strip()
    if not sn:
        return None
    for v in edge_all_voices():
        if str(v.get("ShortName", "")) == sn:
            return v
    return None


def find_by_label(label: str) -> Optional[Dict]:
    lbl = (label or "").strip()
    if not lbl:
        return None
    for v in edge_all_voices():
        if voice_label(v) == lbl:
            return v
    return None


# ------------------------------ self-test ------------------------------
if __name__ == "__main__":  # быстрая проверка из консоли
    print("Refreshing voices…")
    refresh_voices(force=True, log=print)
    print("Locales:", list_locales()[:8], "…")
    ru = edge_voice_choices(lang_prefix="ru")
    print(f"RU choices ({len(ru)}):")
    for s, lbl in ru[:6]:
        print(" ", s, "=>", lbl)
