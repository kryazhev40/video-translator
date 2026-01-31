# video-translator

Инструмент для обработки видео: извлечение/нарезка аудио, распознавание речи (ASR), перевод текста и озвучка (TTS), сборка результата.

## Структура
- `main.py` — точка входа
- `pipeline.py` — общий пайплайн
- `transcription.py` — распознавание речи
- `translation.py` — перевод
- `tts.py`, `tts_edge.py` — озвучка
- `audio_cutter.py`, `media_utils.py` — работа с медиа
- `voice_enhancer.py` — улучшение голоса
- `config.py` — настройки

## Установка
1) Python 3.10+ (лучше 3.11)
2) Создать и активировать venv:
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
