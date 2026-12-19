"""ASR data types, provider protocol, audio format helpers, and transcript normalizer bridge."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from backend.app.models.schemas import ASRProfileId, ASRStatusResponse, ParsedTranscript
from backend.app.parsers.normalizer import (
    DEFAULT_SPEAKER,
    RawUtterance,
    normalize_utterances,
)

SUPPORTED_AUDIO_EXTENSIONS = frozenset(
    {".mp3", ".wav", ".m4a", ".mp4", ".webm", ".ogg", ".flac"}
)


def is_audio_filename(filename: str | None) -> bool:
    """Return True if *filename* has a supported audio or video extension."""
    if not filename:
        return False
    return Path(filename).suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS


@dataclass(frozen=True, slots=True)
class ASRSegment:
    """Single timestamped speech segment returned by an ASR provider."""

    start_sec: float
    end_sec: float
    text: str


@dataclass(frozen=True, slots=True)
class ASRTranscriptionResult:
    """Structured result returned by an ASR transcription run."""

    segments: list[ASRSegment]
    detected_language: str
    duration_sec: float


class ASRProvider(Protocol):
    """Protocol implemented by local Whisper ASR providers and deterministic test mocks."""

    def transcribe(
        self,
        audio_path: Path,
        profile: ASRProfileId = "small",
        language: str | None = None,
        on_progress: Callable[[float, float], None] | None = None,
    ) -> ASRTranscriptionResult:
        """Transcribe an audio/video file into timestamped segments."""
        ...

    def get_status(self) -> ASRStatusResponse:
        """Return local ASR availability, compute device, and model cache status."""
        ...

    def download_model(self, profile: ASRProfileId) -> bool:
        """Download the specified ASR profile into the local cache directory."""
        ...

    def is_model_downloaded(self, profile: ASRProfileId) -> bool:
        """Return True if the specified ASR profile is present in the local cache."""
        ...


def asr_result_to_parsed_transcript(result: ASRTranscriptionResult) -> ParsedTranscript:
    """Convert an ``ASRTranscriptionResult`` into a normalized ``ParsedTranscript``.

    Each non-empty Whisper segment becomes a distinct ``[U001..Un]`` utterance
    preserving exact ``start_sec``, ``end_sec``, ``start_char``, and ``end_char`` offsets.
    """
    raw_utterances = [
        RawUtterance(
            speaker=DEFAULT_SPEAKER,
            text=seg.text,
            start_sec=max(0.0, float(seg.start_sec)),
            end_sec=max(float(seg.start_sec), float(seg.end_sec)),
            allow_merge_without_timestamps=False,
        )
        for seg in result.segments
        if seg.text and seg.text.strip()
    ]

    # Disable same-speaker merging so each Whisper segment keeps its own U-code & timestamps.
    parsed = normalize_utterances(
        raw_utterances,
        source_format="audio",
        max_merge_gap_sec=float("-inf"),
    )

    if not parsed.utterances:
        fallback_lang = "pl" if result.detected_language.lower().startswith("pl") else "en"
        return parsed.model_copy(update={"detected_language": fallback_lang})

    return parsed
