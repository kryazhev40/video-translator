# config.py — централизованная конфигурация проекта
from __future__ import annotations

import os
import shutil
from pathlib import Path

# ------------------------ helpers ------------------------
def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "y", "on")

def _env_int(name: str, default: int) -> int:
    v = os.getenv(name)
    if v is None:
        return default
    try:
        return int(v)
    except Exception:
        return default

def _env_float(name: str, default: float) -> float:
    v = os.getenv(name)
    if v is None:
        return default
    try:
        return float(v)
    except Exception:
        return default

def _env_str(name: str, default: str) -> str:
    v = os.getenv(name)
    return default if v is None else str(v)

# ============================== FFmpeg ==============================
# УКАЖИТЕ путь к вашему ffmpeg.exe (можно переопределить переменной окружения FFMPEG_PATH)
FFMPEG_PATH = _env_str(
    "FFMPEG_PATH",
    r"C:\Users\kryaz\PycharmProjects\Video_Translator\ffmpeg-7.1.1-essentials_build\ffmpeg.exe",
)

# Добавим ffmpeg/ffprobe в PATH, чтобы pydub и подпроцессы их находили
_ffmpeg_dir = str(Path(FFMPEG_PATH).parent)
if _ffmpeg_dir and _ffmpeg_dir not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")

_ffprobe_path = str(Path(FFMPEG_PATH).with_name("ffprobe.exe"))
if os.path.isfile(_ffprobe_path):
    _ffprobe_dir = str(Path(_ffprobe_path).parent)
    if _ffprobe_dir and _ffprobe_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _ffprobe_dir + os.pathsep + os.environ.get("PATH", "")

# =========================== LM Studio API ==========================
LMSTUDIO_API   = _env_str("LMSTUDIO_API", "http://localhost:1234/v1/chat/completions")
LMSTUDIO_MODEL = _env_str("LMSTUDIO_MODEL", "local-model")

# ======================== АУДИО / TTS ПАРАМЕТРЫ =====================
TTS_SR      = 48000
# edge | silero | xtts
TTS_BACKEND = _env_str("TTS_BACKEND", "edge").lower()

# ---- Edge / Neural TTS ----
EDGE_TTS_FAILOVER_TO_SILERO   = _env_bool("EDGE_TTS_FAILOVER_TO_SILERO", True)
EDGE_TTS_VOICE                = _env_str("EDGE_TTS_VOICE", "ru-RU-SvetlanaNeural")
EDGE_TTS_STYLE                = _env_str("EDGE_TTS_STYLE", "general")
EDGE_TTS_STYLE_DEGREE         = _env_float("EDGE_TTS_STYLE_DEGREE", 0.90)

EDGE_TTS_RATE                 = _env_str("EDGE_TTS_RATE", "+0%")
EDGE_TTS_PITCH                = _env_str("EDGE_TTS_PITCH", "+0Hz")
EDGE_TTS_VOLUME               = _env_str("EDGE_TTS_VOLUME", "+0%")
EDGE_TTS_SENTENCE_PAUSE_MS    = _env_int("EDGE_TTS_SENTENCE_PAUSE_MS", 40)
EDGE_TTS_MAX_CHARS            = _env_int("EDGE_TTS_MAX_CHARS", 3000)

# Допуск при точной подгонке сегмента (используется в tts_edge.py)
EDGE_TARGET_TOLERANCE_MS      = _env_int("EDGE_TARGET_TOLERANCE_MS", 120)

# ---- Silero ----
SILERO_VOICES_V4   = ["baya", "kseniya", "xenia", "eugene", "random"]
SILERO_DEFAULT_VOICE = _env_str("SILERO_DEFAULT_VOICE", "baya")

# ---- XTTS ----
XTTS_REF_WAV = _env_str("XTTS_REF_WAV", r"")

# Языковая карта (для логов/промптов)
LANG_NAME_MAP = {
    "en": "English",
    "ru": "Russian",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
}

# =================== ГРУППИРОВКА СЕГМЕНТОВ (utils.py) ====================
# Анти-микроблок: минимальная длительность «предложения» (мс)
MIN_BLOCK_MS        = _env_int("MIN_BLOCK_MS", 900)
# Максимальная длина текста (символов) в группируемом блоке
MAX_SENTENCE_CHARS  = _env_int("MAX_SENTENCE_CHARS", 420)

# =================== МИКШИРОВАНИЕ / СБОРКА ВИДЕО ====================
TTS_GAIN_DB         = _env_float("TTS_GAIN_DB", 2.5)
KEEP_ORIGINAL_AUDIO = _env_bool("KEEP_ORIGINAL_AUDIO", False)
AUDIO_BITRATE_KBPS  = _env_int("AUDIO_BITRATE_KBPS", 192)

# ======================== УЛУЧШЕНИЕ ЗВУКА ===========================
ENABLE_VOICE_ENHANCER = _env_bool("ENABLE_VOICE_ENHANCER", True)
ENHANCER_STRATEGY     = _env_str("ENHANCER_STRATEGY", "LAMP").upper()  # OFF|DEESSER_ONLY|HPF_ONLY|ARNNDN|DFN3|DFN3+ARNNDN|AFFTDN|FULL|LAMP|AUTO
HPF_HZ                = _env_int("HPF_HZ", 80)
LPF_HZ                = _env_int("LPF_HZ", 10000)
ARNNDN_MODEL          = _env_str("ARNNDN_MODEL", r"rnnoise-models\somnolent-hogwash-2018-09-01.nn")

# ===================== АНТИ-«МЕТАЛЛ» / TIME-STRETCH =================
# На Windows по умолчанию безопасно использовать встроенный FFmpeg atempo.
# auto | rubberband | pyrubberband | atempo | sonic
TIME_STRETCH_BACKEND        = _env_str("TIME_STRETCH_BACKEND", "atempo").lower()
# Политика замедления (по умолчанию выключена — меньше артефактов)
TIME_STRETCH_ALLOW_SLOWDOWN = _env_bool("TIME_STRETCH_ALLOW_SLOWDOWN", False)

# Опции для коротких окон
FAST_STRETCH_SHORT_MAX_TEMPO     = _env_float("FAST_STRETCH_SHORT_MAX_TEMPO", 1.5)
FAST_STRETCH_SHORT_MAX_TARGET_MS = _env_int("FAST_STRETCH_SHORT_MAX_TARGET_MS", 8000)

# Если сегмент сильно короче окна — добиваем тишиной, а не лупом хвоста
UNDERFILL_SILENCE_RATIO = _env_float("UNDERFILL_SILENCE_RATIO", 0.35)

# Пути к внешним утилитам (используются в timefit/tts при выборе соответствующих бэкендов)
RUBBERBAND_BIN = _env_str("RUBBERBAND_BIN", shutil.which("rubberband") or "rubberband")
SOX_BIN        = _env_str("SOX_BIN",        shutil.which("sox")        or "sox")
SONIC_BIN      = _env_str("SONIC_BIN",      shutil.which("sonic")      or "sonic")  # CLI из libsonic
# Режим Rubber Band: r2 (быстрый) | r3 (качественный)
RUBBERBAND_MODE       = _env_str("RUBBERBAND_MODE", "r3").lower()
# Доп. параметры Rubber Band (строка, пойдёт прямо в CLI)
RUBBERBAND_EXTRA_ARGS  = _env_str("RUBBERBAND_EXTRA_ARGS", "--formant --crisp 3")

# ============================ ЛОГИ ============================
LOG_LEVEL = _env_str("LOG_LEVEL", "INFO").upper()
LOG_FILE  = _env_str("LOG_FILE", "")

# =========================== Forced Alignment ===========================
# Включение/выбор бэкенда выравнивания (подсказки пунктуации для timefit)
ENABLE_FORCED_ALIGNMENT  = _env_bool("ENABLE_FORCED_ALIGNMENT", True)
# auto | whisperx | mfa | off
# По умолчанию off — запуск быстрее и без тяжёлых зависимостей.
FORCED_ALIGNMENT_BACKEND = _env_str("FORCED_ALIGNMENT_BACKEND", "off").lower()

# WhisperX (если выбран)
WHISPERX_MODEL        = _env_str("WHISPERX_MODEL", "large-v3")
WHISPERX_COMPUTE_TYPE = _env_str("WHISPERX_COMPUTE_TYPE", "float16")  # float16|int8|float32
WHISPERX_DEVICE       = _env_str("WHISPERX_DEVICE", "auto")           # auto|cuda|cpu|mps

# MFA (если выбран)
MFA_BIN                 = _env_str("MFA_BIN", shutil.which("mfa") or "mfa")
MFA_DICTIONARY_PATH     = _env_str("MFA_DICTIONARY_PATH", r"")
MFA_ACOUSTIC_MODEL_PATH = _env_str("MFA_ACOUSTIC_MODEL_PATH", r"")
MFA_G2P_MODEL           = _env_str("MFA_G2P_MODEL", r"")
MFA_TEMP_DIR            = _env_str("MFA_TEMP_DIR", r"")

# Параметры пунктуации (используются aligner/timefit для распределения пауз)
PUNCT_PAUSE_MIN_MS       = _env_int("PUNCT_PAUSE_MIN_MS", 120)
PUNCT_FILL_BUDGET_RATIO  = _env_float("PUNCT_FILL_BUDGET_RATIO", 0.85)
PUNCT_SINGLE_MAX_ADD_MS  = _env_int("PUNCT_SINGLE_MAX_ADD_MS", 380)

# Таймауты для внешних инструментов (сек)
EXT_TOOL_TIMEOUT = _env_int("EXT_TOOL_TIMEOUT", 180)

# Язык для aligner по умолчанию (когда не очевидно)
DEFAULT_ALIGNMENT_LANG = _env_str("DEFAULT_ALIGNMENT_LANG", "ru")
LMSTUDIO_API = "http://127.0.0.1:1234/v1/chat/completions"  # замени 1234 на твой порт из LM Studio