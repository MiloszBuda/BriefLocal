"""Local faster-whisper ASR provider with CUDA/CPU auto-detection and VRAM cleanup."""

from __future__ import annotations

import gc
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from backend.app.asr.provider import ASRSegment, ASRTranscriptionResult
from backend.app.config import ASR_PROFILES, Settings
from backend.app.models.schemas import ASRProfileId, ASRProfileInfo, ASRStatusResponse

logger = logging.getLogger(__name__)


class ASRError(RuntimeError):
    """Raised when local ASR transcription or model download fails."""


class FasterWhisperProvider:
    """Local ``faster-whisper`` ASR provider optimized for 4 GB VRAM and offline usage.

    - Auto-detects CUDA via ``ctranslate2.get_cuda_device_count()`` (``int8_float16`` on CUDA,
      automatic fallback to CPU ``int8`` if CUDA is absent or fails to initialize).
    - Stores weights strictly inside ``settings.whisper_cache_dir``.
    - Uses ``local_files_only=True`` once a model is cached locally so offline runs never
      touch the network.
    - Explicitly frees the Whisper model (``del model; gc.collect()``) in ``finally:``
      immediately after transcription so local Ollama gets full VRAM.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._cache_dir = Path(settings.whisper_cache_dir)
        self._lock = threading.Lock()
        self._downloading_profile: ASRProfileId | None = None
        self._download_error: str | None = None
        self._force_cpu = False

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    def _is_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
        except Exception:
            return False
        return True

    def _detect_device(self) -> Literal["cuda", "cpu"]:
        if self._force_cpu:
            return "cpu"
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                return "cuda"
        except Exception:
            return "cpu"
        return "cpu"

    def _profile_spec(self, profile: ASRProfileId) -> tuple[str, str]:
        spec = self._settings.get_asr_profile(profile)
        return spec.id, spec.model_name

    def is_model_downloaded(self, profile: ASRProfileId) -> bool:
        """Check strictly offline whether *profile* exists in ``whisper_cache_dir``."""
        if not self._cache_dir.is_dir():
            return False
        _, model_name = self._profile_spec(profile)
        try:
            from faster_whisper.utils import download_model as fw_download_model

            model_dir = Path(
                fw_download_model(
                    model_name,
                    local_files_only=True,
                    cache_dir=str(self._cache_dir),
                )
            )
            return model_dir.is_dir() and (model_dir / "model.bin").is_file()
        except Exception:
            return False

    def get_status(self) -> ASRStatusResponse:
        available = self._is_available()
        active_device = self._detect_device()
        with self._lock:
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
                    downloaded=self.is_model_downloaded(profile_id),
                )
            )

        default_profile: ASRProfileId = (
            "large-v3-turbo"
            if self._settings.default_asr_profile == "large-v3-turbo"
            else "small"
        )
        return ASRStatusResponse(
            available=available,
            active_device=active_device,
            default_profile=default_profile,
            cache_dir=str(self._cache_dir),
            profiles=profiles,
            downloading_profile=downloading_profile,
            download_error=download_error,
        )

    def mark_download_started(
        self,
        profile: ASRProfileId,
    ) -> Literal["already_downloaded", "started", "in_progress"]:
        """Atomically transition download state before launching a background task."""
        if self.is_model_downloaded(profile):
            return "already_downloaded"
        with self._lock:
            if self._downloading_profile is not None:
                return "in_progress"
            self._downloading_profile = profile
            self._download_error = None
            return "started"

    def download_model(self, profile: ASRProfileId) -> bool:
        """Download *profile* into ``whisper_cache_dir``, updating thread-safe download state."""
        _, model_name = self._profile_spec(profile)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            self._downloading_profile = profile
            self._download_error = None

        try:
            from faster_whisper.utils import download_model as fw_download_model

            fw_download_model(
                model_name,
                local_files_only=False,
                cache_dir=str(self._cache_dir),
            )
            return True
        except Exception as exc:
            logger.exception("Failed to download faster-whisper model %s", model_name)
            with self._lock:
                self._download_error = str(exc)
            return False
        finally:
            with self._lock:
                if self._downloading_profile == profile:
                    self._downloading_profile = None

    def _run_with_device(
        self,
        *,
        model_name: str,
        audio_path: Path,
        device: Literal["cuda", "cpu"],
        local_files_only: bool,
        language: str | None,
        on_progress: Callable[[float, float], None] | None,
    ) -> ASRTranscriptionResult:
        from faster_whisper import WhisperModel

        compute_type = "int8_float16" if device == "cuda" else "int8"
        model: Any = None
        try:
            model = WhisperModel(
                model_name,
                device=device,
                compute_type=compute_type,
                download_root=str(self._cache_dir),
                local_files_only=local_files_only,
            )
            segments_iter, info = model.transcribe(
                str(audio_path),
                language=language,
                vad_filter=True,
                beam_size=5,
            )
            duration_sec = float(getattr(info, "duration", 0.0) or 0.0)
            detected_language = str(getattr(info, "language", None) or language or "pl")

            segments: list[ASRSegment] = []
            for seg in segments_iter:
                seg_start = max(0.0, float(seg.start))
                seg_end = max(seg_start, float(seg.end))
                seg_text = str(seg.text).strip()
                if seg_text:
                    segments.append(
                        ASRSegment(
                            start_sec=seg_start,
                            end_sec=seg_end,
                            text=seg_text,
                        )
                    )
                if on_progress is not None:
                    on_progress(seg_end, duration_sec)

            if duration_sec <= 0.0 and segments:
                duration_sec = segments[-1].end_sec

            return ASRTranscriptionResult(
                segments=segments,
                detected_language=detected_language,
                duration_sec=duration_sec,
            )
        finally:
            if model is not None:
                del model
            gc.collect()

    def transcribe(
        self,
        audio_path: Path,
        profile: ASRProfileId = "small",
        language: str | None = None,
        on_progress: Callable[[float, float], None] | None = None,
    ) -> ASRTranscriptionResult:
        """Transcribe *audio_path* using ``faster-whisper`` and free VRAM/RAM immediately."""
        if not audio_path.is_file():
            raise ASRError(f"Audio file not found: {audio_path}")

        _, model_name = self._profile_spec(profile)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        local_files_only = self.is_model_downloaded(profile)
        device = self._detect_device()

        try:
            return self._run_with_device(
                model_name=model_name,
                audio_path=audio_path,
                device=device,
                local_files_only=local_files_only,
                language=language,
                on_progress=on_progress,
            )
        except Exception as exc:
            if device == "cuda":
                logger.warning(
                    "CUDA faster-whisper execution failed (%s); falling back to CPU int8.",
                    exc,
                )
                self._force_cpu = True
                try:
                    return self._run_with_device(
                        model_name=model_name,
                        audio_path=audio_path,
                        device="cpu",
                        local_files_only=self.is_model_downloaded(profile),
                        language=language,
                        on_progress=on_progress,
                    )
                except Exception as cpu_exc:
                    raise ASRError(f"Local ASR transcription failed: {cpu_exc}") from cpu_exc
            raise ASRError(f"Local ASR transcription failed: {exc}") from exc
