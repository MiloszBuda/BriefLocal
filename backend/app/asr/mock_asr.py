"""Deterministic offline MockASRProvider for fast tests and --mock CLI runs."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from backend.app.asr.provider import ASRSegment, ASRTranscriptionResult
from backend.app.config import ASR_PROFILES
from backend.app.models.schemas import ASRProfileId, ASRProfileInfo, ASRStatusResponse

_DEFAULT_MOCK_SEGMENTS: tuple[ASRSegment, ...] = (
    ASRSegment(
        start_sec=0.0,
        end_sec=14.5,
        text="Cześć, zaczynamy sync Q3 dla płatności BLIK One-Click oraz wydajności API v2.",
    ),
    ASRSegment(
        start_sec=15.0,
        end_sec=32.0,
        text=(
            "API v2 jest na stagingu, ale podczas testów obciążeniowych PostgreSQL ma wysokie "
            "latency przy 800 req/s."
        ),
    ),
    ASRSegment(
        start_sec=33.0,
        end_sec=52.0,
        text=(
            "Decyzja: wdrażamy PgBouncer i indeks złożony do piątku 11 października, "
            "a release na produkcję robimy 15 października z feature flagą."
        ),
    ),
    ASRSegment(
        start_sec=53.0,
        end_sec=71.5,
        text="Marek wdroży PgBouncer i doda indeks złożony do czwartku 10 października.",
    ),
    ASRSegment(
        start_sec=72.0,
        end_sec=89.0,
        text=(
            "Kasia wyśle zaktualizowany harmonogram wdrożenia do klienta FinPay "
            "do jutra do 12:00."
        ),
    ),
    ASRSegment(
        start_sec=90.0,
        end_sec=112.0,
        text="Ryzyko: brak pełnego pokrycia on-call SRE w weekend bezpośrednio po release.",
    ),
)


class MockASRProvider:
    """Zero-download, deterministic ASR provider for automated tests and CLI ``--mock`` mode."""

    def __init__(
        self,
        *,
        cache_dir: str | Path = "data/whisper_cache",
        active_device: Literal["cuda", "cpu"] = "cpu",
        default_profile: ASRProfileId = "small",
        downloaded_profiles: set[ASRProfileId] | None = None,
        segments: list[ASRSegment] | None = None,
        detected_language: str = "pl",
        duration_sec: float = 112.0,
    ) -> None:
        self._cache_dir = str(cache_dir)
        self._active_device = active_device
        self._default_profile = default_profile
        self._downloaded: set[ASRProfileId] = (
            set(downloaded_profiles) if downloaded_profiles is not None else {"small"}
        )
        self._segments = list(segments) if segments is not None else list(_DEFAULT_MOCK_SEGMENTS)
        self._detected_language = detected_language
        self._duration_sec = duration_sec
        self._lock = threading.Lock()
        self._downloading_profile: ASRProfileId | None = None
        self._download_error: str | None = None
        self.transcribe_calls: list[dict[str, object]] = []

    def is_model_downloaded(self, profile: ASRProfileId) -> bool:
        with self._lock:
            return profile in self._downloaded

    def get_status(self) -> ASRStatusResponse:
        with self._lock:
            downloaded_snapshot = set(self._downloaded)
            downloading_profile = self._downloading_profile
            download_error = self._download_error

        profiles: list[ASRProfileInfo] = []
        for pid, spec in ASR_PROFILES.items():
            profile_id: ASRProfileId = "small" if pid == "small" else "large-v3-turbo"
            profiles.append(
                ASRProfileInfo(
                    id=profile_id,
                    label=spec.label,
                    model_name=spec.model_name,
                    size_hint=spec.size_hint,
                    description=spec.description,
                    downloaded=profile_id in downloaded_snapshot,
                )
            )

        return ASRStatusResponse(
            available=True,
            active_device=self._active_device,
            default_profile=self._default_profile,
            cache_dir=self._cache_dir,
            profiles=profiles,
            downloading_profile=downloading_profile,
            download_error=download_error,
        )

    def mark_download_started(
        self, profile: ASRProfileId
    ) -> Literal["already_downloaded", "started", "in_progress"]:
        with self._lock:
            if profile in self._downloaded:
                return "already_downloaded"
            if self._downloading_profile is not None:
                return "in_progress"
            self._downloading_profile = profile
            self._download_error = None
            return "started"

    def download_model(self, profile: ASRProfileId) -> bool:
        with self._lock:
            self._downloaded.add(profile)
            if self._downloading_profile == profile:
                self._downloading_profile = None
            self._download_error = None
        return True

    def transcribe(
        self,
        audio_path: Path,
        profile: ASRProfileId = "small",
        language: str | None = None,
        on_progress: Callable[[float, float], None] | None = None,
    ) -> ASRTranscriptionResult:
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        self.transcribe_calls.append(
            {
                "audio_path": str(audio_path),
                "profile": profile,
                "language": language,
            }
        )

        for seg in self._segments:
            if on_progress is not None:
                on_progress(seg.end_sec, self._duration_sec)

        return ASRTranscriptionResult(
            segments=list(self._segments),
            detected_language=language or self._detected_language,
            duration_sec=self._duration_sec,
        )
