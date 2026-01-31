# translation.py — LLM-перевод текста и имён файлов через LM Studio (OpenAI-совместимый API)
from __future__ import annotations

import re
import time
from typing import List, Dict, Callable, Tuple, Optional

import requests

try:
    import config as CFG
    LMSTUDIO_API = getattr(CFG, "LMSTUDIO_API", "http://127.0.0.1:1234/v1/chat/completions")
    LMSTUDIO_MODEL = getattr(CFG, "LMSTUDIO_MODEL", "local-model")
except Exception:
    # Фолбэк — пригодится для изолированных тестов модуля
    LMSTUDIO_API = "http://127.0.0.1:1234/v1/chat/completions"
    LMSTUDIO_MODEL = "local-model"


# ----------------------------- вспомогательные -----------------------------

_ILLEGAL_FS_CHARS = r'<>:"/\\|?*'
_ILLEGAL_FS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1F]')  # + control chars
_SPACE_RE = re.compile(r"\s+")
_TRAILING_DOTS_SPACES_RE = re.compile(r"[\. ]+$")


def _sanitize_filename(name: str, max_len: int = 120) -> str:
    """
    Делает имя файла безопасным для Windows/macOS/Linux:
      - убирает запрещённые символы, управляющие символы
      - нормализует пробелы
      - обрезает слишком длинные имена
      - убирает точки/пробелы в конце (Windows)
    """
    if not name:
        return "output"
    s = name.strip()
    # заменяем запрещённые символы на пробел
    s = _ILLEGAL_FS_RE.sub(" ", s)
    # нормализуем пробелы
    s = _SPACE_RE.sub(" ", s).strip()
    # запрещённые базовые имена в Windows (CON, PRN, NUL, AUX, COM1.., LPT1..)
    forbidden = {"CON","PRN","AUX","NUL","COM1","COM2","COM3","COM4","COM5","COM6","COM7","COM8","COM9",
                 "LPT1","LPT2","LPT3","LPT4","LPT5","LPT6","LPT7","LPT8","LPT9"}
    if s.upper() in forbidden:
        s = f"{s}_file"
    # обрезаем
    if len(s) > max_len:
        s = s[:max_len].rstrip()
    # убираем точки/пробелы на конце (Windows)
    s = _TRAILING_DOTS_SPACES_RE.sub("", s)
    return s or "output"


def _clean_text_for_llm(text: str) -> str:
    # мягкая очистка для промпта (без кода/ссылок/мусора)
    t = (text or "").strip()
    if not t:
        return ""
    t = re.sub(r"```.*?```", " ", t, flags=re.DOTALL)
    t = re.sub(r"`[^`]*`", " ", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _lmstudio_chat(system_prompt: str, user_prompt: str,
                   temperature: float = 0.2,
                   max_tokens: int = 1024,
                   log: Optional[Callable[[str], None]] = None) -> str:
    """
    Синхронный вызов OpenAI-совместимого /v1/chat/completions LM Studio.
    Возвращаем чистый текст ответа (choices[0].message.content) или "" при ошибке.
    """
    try:
        payload = {
            "model": LMSTUDIO_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        r = requests.post(LMSTUDIO_API, json=payload, timeout=40)
        r.raise_for_status()
        data = r.json()
        content = (
            (data.get("choices") or [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        return content.strip()
    except Exception as e:
        if log:
            log(f"[LLM] Ошибка запроса к LM Studio: {e}")
        return ""


# ----------------------------- публичные API -----------------------------

def pipeline_translate_blocks(
    semantic_blocks: List[Dict],
    src_lang_name: str,
    log_func: Callable[[str], None],
    should_stop: Callable[[], bool],
) -> List[str]:
    """
    Переводит список осмысленных блоков (после группировки) на русский для дубляжа.
    Возвращает список строк той же длины.
    """
    if not semantic_blocks:
        return []

    system_prompt = (
        "Ты — профессиональный локализатор видео (дубляж) на русский. "
        "Переводи короткие реплики естественно и разговорно, сохраняя смысл, стиль и намерение автора. Правила:\n"
        "1) Отвечай только переводом, без кавычек, меток и оформления — чистый русский текст.\n"
        "2) Числа и имена собственные передавай точно; названия языков/библиотек/функций и ключевые слова кода "
        "(например, Python, print, len, input) оставляй как в оригинале; общую ИТ-терминологию локализуй корректно.\n"
        "4) Сохраняй длительность близкой к исходной  для совпадения по таймингам.\n"
        "5) Не добавляй пояснений, комментариев.\n"
        "6) Пиши грамотно."
    )

    out: List[str] = []
    for i, blk in enumerate(semantic_blocks, 1):
        if should_stop():
            # на остановке возвращаем уже готовое — пайплайн это корректно обработает
            break

        src_text = _clean_text_for_llm(blk.get("text", ""))
        if not src_text:
            out.append("")
            continue

        # короткая подсказка про контекст и язык-источник
        user_prompt = (
            f"Исходный язык: {src_lang_name or 'English'}.\n"
            f"Переведи для дубляжа на русский естественно и кратко.\n\n"
            f"Текст:\n{src_text}"
        )

        # несколько попыток на случай кратковременных ошибок
        translated = ""
        for attempt in range(2):
            translated = _lmstudio_chat(system_prompt, user_prompt, temperature=0.2, max_tokens=768, log=log_func)
            translated = translated.strip()
            # иногда модели оборачивают ответ в кавычки или добавляют «Русский: …»
            translated = re.sub(r"^Русский\s*:\s*", "", translated, flags=re.I).strip().strip('"').strip("“”«»")
            if translated:
                break
            time.sleep(0.4)

        if not translated:
            # фолбэк: вернём исходник — пайплайн синтезирует как есть (лучше, чем падение)
            log_func(f"[LLM] Пустой ответ для блока {i}, использую исходный текст.")
            translated = src_text

        out.append(translated)

    # выравниваем длину (на случай прерывания)
    if len(out) < len(semantic_blocks):
        out.extend([""] * (len(semantic_blocks) - len(out)))

    return out


def translate_filename(original_basename: str, log_func: Callable[[str], None]) -> str:
    """
    Переводит имя файла на русский и делает его безопасным для файловой системы.
    Если LLM недоступен — аккуратно «очищает» оригинальное имя.
    """
    base = (original_basename or "").strip()
    if not base:
        return "output"

    # лёгкая очистка мусора в исходнике
    src = _clean_text_for_llm(base)

    system_prompt = (
        "Ты переводишь имена видеофайлов для локализованной версии. "
        "Дай КОРОТКИЙ естественный русский вариант без кавычек и без лишней пунктуации. "
        "Не добавляй комментарии, только текст имени."
    )
    user_prompt = f"Оригинальное имя: {src}\nКороткий русский вариант:"

    name = _lmstudio_chat(system_prompt, user_prompt, temperature=0.2, max_tokens=64, log=log_func).strip()
    name = name.strip('"').strip("“”«»").strip()
    if not name:
        name = src  # фолбэк

    safe = _sanitize_filename(name, max_len=120)
    if not safe:
        safe = _sanitize_filename(src, max_len=120)

    return safe
