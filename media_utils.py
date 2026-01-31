# media_utils.py — извлечение/микс/сборка аудио для конвейера
# Формат проекта: все внутренние WAV → 48 kHz / stereo / PCM16

from __future__ import annotations
import os
import subprocess
from pathlib import Path
from typing import Optional

from pydub import AudioSegment

from config import FFMPEG_PATH
from utils import ensure_parent_dir

# -------------------------------------------------------------
# Настройка pydub под локальный FFmpeg/FFprobe
AudioSegment.converter = FFMPEG_PATH
try:
    AudioSegment.ffmpeg = FFMPEG_PATH
    ffprobe_guess = str(Path(FFMPEG_PATH).with_name("ffprobe.exe"))
    if os.path.exists(ffprobe_guess):
        AudioSegment.ffprobe = ffprobe_guess
except Exception:
    pass

# -------------------------------------------------------------
# Исключение c логом stderr FFmpeg
class FFmpegError(RuntimeError):
    def __init__(self, message: str, stderr: bytes | None = None):
        super().__init__(message)
        self.stderr = stderr

def _run_ffmpeg(args: list[str]) -> None:
    """
    Безопасный запуск FFmpeg. Любой ненулевой код → FFmpegError со stderr для диагностики.
    """
    cmd = [FFMPEG_PATH] + args
    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.CalledProcessError as e:
        stderr_txt = (e.stderr or b"").decode("utf-8", errors="ignore")
        raise FFmpegError(f"FFmpeg failed: {' '.join(cmd)}\n{stderr_txt}", e.stderr)
    except FileNotFoundError:
        raise FFmpegError(f"FFmpeg not found at path: {FFMPEG_PATH}")

# -------------------------------------------------------------
# Унификация аудио
def _ensure_48k_stereo(a: AudioSegment) -> AudioSegment:
    if a.frame_rate != 48000:
        a = a.set_frame_rate(48000)
    if a.channels != 2:
        a = a.set_channels(2)
    return a

def _pad_or_trim(a: AudioSegment, target_ms: int) -> AudioSegment:
    if target_ms <= 0:
        return AudioSegment.silent(duration=0)
    if len(a) < target_ms:
        return a + AudioSegment.silent(duration=target_ms - len(a))
    if len(a) > target_ms:
        return a[:target_ms]
    return a

# -------------------------------------------------------------
# Извлечение аудио из видео

def extract_audio(video_path: str, audio_path: str) -> None:
    """
    LQ-аудио для ASR: WAV 16 kHz mono PCM16.
    """
    ensure_parent_dir(audio_path)
    _run_ffmpeg([
        "-y", "-hide_banner", "-nostdin",
        "-i", video_path,
        "-vn", "-sn", "-dn",
        "-acodec", "pcm_s16le",
        "-ar", "16000", "-ac", "1",
        audio_path
    ])

def extract_hq_audio(video_path: str, audio_path: str) -> None:
    """
    HQ-аудио для микширования: WAV 48 kHz stereo PCM16.
    """
    ensure_parent_dir(audio_path)
    _run_ffmpeg([
        "-y", "-hide_banner", "-nostdin",
        "-i", video_path,
        "-vn", "-sn", "-dn",
        "-acodec", "pcm_s16le",
        "-ar", "48000", "-ac", "2",
        audio_path
    ])

# -------------------------------------------------------------
# Микширование новой озвучки с оригиналом

def mix_audio(
    original_audio_path: str,
    new_audio_path: str,
    output_path: str,
    background_volume_db: float,
    *,
    tts_gain_db: float = 0.0
) -> None:
    """
    Смешивает оригинал и новую TTS-дорожку без нормализации/лимитеров.
      - Оба источника приводятся к 48k/stereo.
      - Длины выравниваются по длине оригинала.
      - Применяются заданные гейны (дБ).
    """
    ensure_parent_dir(output_path)

    orig = AudioSegment.from_wav(original_audio_path)
    tts  = AudioSegment.from_wav(new_audio_path)

    orig = _ensure_48k_stereo(orig)
    tts  = _ensure_48k_stereo(tts)

    target_ms = len(orig)
    tts  = _pad_or_trim(tts, target_ms)
    orig = _pad_or_trim(orig, target_ms)

    # Громкости
    if abs(background_volume_db) > 1e-9:
        orig = orig + background_volume_db
    if abs(tts_gain_db) > 1e-9:
        tts = tts + tts_gain_db

    mixed = orig.overlay(tts)
    mixed.export(
        output_path,
        format="wav",
        parameters=["-ar", "48000", "-ac", "2"]
    )

# -------------------------------------------------------------
# Сборка финального видео

def merge_audio_video(
    video_path: str,
    audio_path: str,
    output_path: str,
    *,
    keep_original_audio: bool = False,
    audio_bitrate_kbps: int = 192
) -> None:
    """
    Объединяет исходное видео с новой аудиодорожкой.
    Опции:
      - keep_original_audio=True → оригинал остаётся вторым/первым треком (не по умолчанию),
        новая дорожка помечается как default.
      - audio_bitrate_kbps — битрейт AAC.
    """
    ensure_parent_dir(output_path)

    if keep_original_audio:
        # 2 аудиотрека: 0:a:0? (оригинал, опционально), 1:a:0 (новая, default)
        _run_ffmpeg([
            "-y", "-hide_banner", "-nostdin",
            "-i", video_path, "-i", audio_path,
            "-map", "0:v:0",
            "-map", "0:a:0?",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", f"{int(audio_bitrate_kbps)}k",
            "-ar", "48000", "-ac", "2",
            "-disposition:a:0", "0",
            "-disposition:a:1", "default",
            "-movflags", "+faststart",
            "-shortest",
            output_path
        ])
    else:
        # Заменяем аудио полностью
        _run_ffmpeg([
            "-y", "-hide_banner", "-nostdin",
            "-i", video_path, "-i", audio_path,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", f"{int(audio_bitrate_kbps)}k",
            "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart",
            "-shortest",
            output_path
        ])
