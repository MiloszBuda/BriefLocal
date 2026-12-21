"""Local faster-whisper ASR provider with CUDA/CPU auto-detection and VRAM cleanup."""

from __future__ import annotations

import gc
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import httpx

from backend.app.asr.provider import ASRSegment, ASRTranscriptionResult
from backend.app.config import ASR_PROFILES, Settings
from backend.app.models.schemas import ASRProfileId, ASRProfileInfo, ASRStatusResponse

logger = logging.getLogger(__name__)

_TOKENIZER_FILES = ("tokenizer.json", "vocabulary.txt", "vocabulary.json")
_CUDA_INIT_ERROR_MARKERS = (
    "cuda",
    "cudnn",
    "cublas",
    "ctranslate2",
    "nvrtc",
    "nvcuda",
    "driver version",
    "no kernel image",
    "not compiled with cuda",
    "cublas64",
    "cudnn64",
    "device-side assert",
)
_CUDA_OOM_ERROR_MARKERS = (
    "out of memory",
    "cuda oom",
    "oom",
    "allocated memory",
    "cannot allocate memory",
)


def _iter_exception_messages(exc: BaseException) -> str:
    """Collect lowercased messages across an exception and its cause/context chain."""
    parts: list[str] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parts.append(f"{type(cur).__name__}: {cur}".lower())
        cur = cur.__cause__ or cur.__context__
    return " | ".join(parts)


def _is_cuda_oom_error(exc: BaseException) -> bool:
    msg = _iter_exception_messages(exc)
    return any(marker in msg for marker in _CUDA_OOM_ERROR_MARKERS)


def _is_cuda_init_error(exc: BaseException) -> bool:
    msg = _iter_exception_messages(exc)
    return any(marker in msg for marker in _CUDA_INIT_ERROR_MARKERS)


class ASRError(RuntimeError):
    """Raised when local ASR transcription or model download fails."""


class FasterWhisperProvider:
    """Local ``faster-whisper`` ASR provider optimized for 4 GB VRAM and offline usage.

    - Auto-detects CUDA via ``ctranslate2.get_cuda_device_count()`` (``int8_float16`` on CUDA,
      automatic fallback to CPU ``int8`` only on actual CUDA/CTranslate2 init or OOM errors).
    - Serializes ``transcribe()`` via a dedicated lock so concurrent jobs never thrash VRAM.
    - Best-effort unloads loaded Ollama models before CUDA transcription to free VRAM.
    - Stores weights strictly inside ``settings.whisper_cache_dir`` and fails fast offline
      with a clear error if the requested model is not cached locally.
    - Explicitly frees the Whisper model (``del model; gc.collect()``) in ``finally:``
      immediately after transcription so local Ollama gets full VRAM.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._cache_dir = Path(settings.whisper_cache_dir)
        self._lock = threading.Lock()
        self._transcribe_lock = threading.Lock()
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

    @staticmethod
    def _has_complete_model_files(model_dir: Path) -> bool:
        """Verify model weights, config, and tokenizer/vocabulary files are all present."""
        if not model_dir.is_dir():
            return False
        model_bin = model_dir / "model.bin"
        config_json = model_dir / "config.json"
        if not (model_bin.is_file() and model_bin.stat().st_size > 0):
            return False
        if not config_json.is_file():
            return False
        return any((model_dir / name).is_file() for name in _TOKENIZER_FILES)

    def is_model_downloaded(self, profile: ASRProfileId) -> bool:
        """Check strictly offline whether *profile* is cached in ``whisper_cache_dir``."""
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
            return self._has_complete_model_files(model_dir)
        except Exception:
            return False

    def clear_downloading_profile(self, profile: ASRProfileId) -> None:
        """Clear ``_downloading_profile`` safely if it matches *profile*."""
        with self._lock:
            if self._downloading_profile == profile:
                self._downloading_profile = None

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
            self.clear_downloading_profile(profile)

    def _unload_ollama_models(self) -> None:
        """Best-effort unload of resident Ollama models before CUDA transcription to free VRAM."""
        base_url = self._settings.ollama_base_url.rstrip("/")
        try:
            with httpx.Client(timeout=httpx.Timeout(2.0, connect=0.5)) as client:
                ps_resp = client.get(f"{base_url}/api/ps")
                if ps_resp.status_code != 200:
                    return
                payload = ps_resp.json()
                models = payload.get("models") if isinstance(payload, dict) else None
                if not isinstance(models, list):
                    return
                for entry in models:
                    if not isinstance(entry, dict):
                        continue
                    model_name = entry.get("name") or entry.get("model")
                    if not isinstance(model_name, str) or not model_name.strip():
                        continue
                    try:
                        client.post(
                            f"{base_url}/api/generate",
                            json={"model": model_name, "keep_alive": 0},
                        )
                    except Exception:
                        continue
        except Exception:
            logger.debug("Skipping Ollama VRAM unload before CUDA ASR (Ollama unreachable).")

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
        """Transcribe *audio_path* using ``faster-whisper`` strictly offline and free VRAM."""
        if not audio_path.is_file():
            raise ASRError(f"Audio file not found: {audio_path}")

        _, model_name = self._profile_spec(profile)
        if not self.is_model_downloaded(profile):
            raise ASRError(
                f"Local Whisper model '{profile}' ({model_name}) is not cached in "
                f"'{self._cache_dir}'. Download the model first before offline transcription."
            )

        with self._transcribe_lock:
            device = self._detect_device()
            if device == "cuda":
                self._unload_ollama_models()

            try:
                return self._run_with_device(
                    model_name=model_name,
                    audio_path=audio_path,
                    device=device,
                    local_files_only=True,
                    language=language,
                    on_progress=on_progress,
                )
            except Exception as exc:
                is_oom = _is_cuda_oom_error(exc)
                is_cuda_init = _is_cuda_init_error(exc)
                if device == "cuda" and (is_cuda_init or is_oom):
                    logger.warning(
                        "CUDA faster-whisper execution failed (%s); falling back to CPU int8.",
                        exc,
                    )
                    if is_cuda_init and not is_oom:
                        self._force_cpu = True
                    try:
                        return self._run_with_device(
                            model_name=model_name,
                            audio_path=audio_path,
                            device="cpu",
                            local_files_only=True,
                            language=language,
                            on_progress=on_progress,
                        )
                    except Exception as cpu_exc:
                        raise ASRError(f"Local ASR transcription failed: {cpu_exc}") from cpu_exc
                raise ASRError(f"Local ASR transcription failed: {exc}") from exc
