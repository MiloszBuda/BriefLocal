"""Local audio/video ASR module (faster-whisper + deterministic mock provider)."""

from .mock_asr import MockASRProvider
from .provider import (
    SUPPORTED_AUDIO_EXTENSIONS,
    ASRProvider,
    ASRSegment,
    ASRTranscriptionResult,
    asr_result_to_parsed_transcript,
    is_audio_filename,
)
from .whisper_provider import ASRError, FasterWhisperProvider

__all__ = [
    "ASRError",
    "ASRProvider",
    "ASRSegment",
    "ASRTranscriptionResult",
    "FasterWhisperProvider",
    "MockASRProvider",
    "SUPPORTED_AUDIO_EXTENSIONS",
    "asr_result_to_parsed_transcript",
    "is_audio_filename",
]
