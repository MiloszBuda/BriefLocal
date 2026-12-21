"""Application configuration, model profiles, scoring weights, and offline guards."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.app.models.schemas import HardwareOverride

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True, slots=True)
class ModelProfileSpec:
    """Configuration for a local Ollama chat model profile."""

    id: str
    label: str
    model_name: str
    num_ctx: int
    description: str
    vram_hint: str
    disable_thinking_for_json: bool = True
    num_gpu: int | None = None


MODEL_PROFILES: dict[str, ModelProfileSpec] = {
    "fast_4gb": ModelProfileSpec(
        id="fast_4gb",
        label="Fast 4GB (Qwen3 4B)",
        model_name="qwen3:4b",
        num_ctx=4096,
        description=(
            "Domyślny szybki model lokalny — zoptymalizowany pod CPU oraz karty od 4 GB VRAM."
        ),
        vram_hint="~2.5–3.0 GB VRAM",
        disable_thinking_for_json=True,
        num_gpu=99,
    ),
    "polish_7b": ModelProfileSpec(
        id="polish_7b",
        label="Polish 7B (Bielik Minitron 7B)",
        model_name="hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q4_K_M",
        num_ctx=4096,
        description="Oficjalny polski model Bielik Minitron 7B (Q4_K_M) dla spotkań PL/Ponglish.",
        vram_hint="~4.5 GB VRAM (lub hybrydowo GPU+RAM)",
        disable_thinking_for_json=False,
        num_gpu=None,
    ),
    "quality_8b": ModelProfileSpec(
        id="quality_8b",
        label="Quality 8B (Qwen3 8B)",
        model_name="qwen3:8b",
        num_ctx=6144,
        description="Wyższa jakość syntezy i benchmarków na mocniejszym GPU / większym kontekście.",
        vram_hint="~5.2 GB VRAM",
        disable_thinking_for_json=True,
        num_gpu=None,
    ),
}

DEFAULT_MODEL_PROFILE = "fast_4gb"
DEFAULT_EMBEDDING_MODEL = "bge-m3"


@dataclass(frozen=True, slots=True)
class ASRProfileSpec:
    """Configuration for a local faster-whisper ASR model profile."""

    id: str
    label: str
    model_name: str
    size_hint: str
    description: str


ASR_PROFILES: dict[str, ASRProfileSpec] = {
    "small": ASRProfileSpec(
        id="small",
        label="Whisper Small · Szybki",
        model_name="small",
        size_hint="~500 MB",
        description="Szybka lokalna transkrypcja PL/EN (domyślny profil).",
    ),
    "large-v3-turbo": ASRProfileSpec(
        id="large-v3-turbo",
        label="Whisper Turbo · Dokładny",
        model_name="large-v3-turbo",
        size_hint="~1.6 GB",
        description="Najwyższa jakość transkrypcji dla języka polskiego i IT Ponglish.",
    ),
}

DEFAULT_ASR_PROFILE = "small"


class Settings(BaseSettings):
    """Runtime settings with strict local/offline defaults.

    All fields can be configured with ``SUMMARY_`` environment variables
    (e.g. ``SUMMARY_DB_PATH``, ``SUMMARY_OLLAMA_BASE_URL``).
    """

    model_config = SettingsConfigDict(
        env_prefix="SUMMARY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Local-only network bindings
    host: str = "127.0.0.1"
    port: int = 8000
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_timeout_sec: float = 300.0
    ollama_stream_read_timeout_sec: float = 120.0
    ollama_num_predict: int = 2048
    ollama_embed_timeout_sec: float = 120.0
    ollama_embed_num_gpu: int | None = 0
    ollama_chat_keep_alive: str = "15m"
    ollama_embed_keep_alive: str = "10m"
    use_llm_reduce_merge: bool = False

    # Local storage
    data_dir: Path | None = None
    db_path: Path = Path("data/summary.db")
    whisper_cache_dir: Path = Path("data/whisper_cache")

    # Model & hardware defaults
    default_model_profile: str = DEFAULT_MODEL_PROFILE
    default_asr_profile: str = DEFAULT_ASR_PROFILE
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    hardware_override: HardwareOverride = "auto"

    # Chunking defaults (dynamically adapted per detected hardware tier)
    chunk_target_tokens: int = 1800
    chunk_max_tokens: int = 2200
    chunk_overlap_utterances: int = 2

    # Role Deep Scan defaults
    deep_scan_top_k: int = 4

    # Configurable hybrid scoring & quota selection weights (used by pipeline & eval ablations)
    w_heur: float = Field(default=0.5, ge=0.0, le=1.0)
    w_llm_global: float = Field(default=0.5, ge=0.0, le=1.0)
    w_emb: float = Field(default=0.5, ge=0.0, le=1.0)
    w_llm_role: float = Field(default=0.5, ge=0.0, le=1.0)
    deprioritize_lambda: float = Field(default=0.35, ge=0.0, le=2.0)
    global_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    role_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    dedup_sim_threshold: float = Field(default=0.84, ge=0.0, le=1.0)
    dedup_auto_merge_threshold: float = Field(default=0.93, ge=0.0, le=1.0)

    @field_validator("host")
    @classmethod
    def _validate_loopback_host(cls, value: str) -> str:
        host = value.strip().lower()
        if host not in LOOPBACK_HOSTS:
            raise ValueError(
                f"Offline mode enforces loopback host ({sorted(LOOPBACK_HOSTS)}), got: {value!r}"
            )
        return host

    @field_validator("ollama_base_url")
    @classmethod
    def _validate_local_ollama_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError(f"Invalid Ollama URL scheme: {value!r}")
        hostname = (parsed.hostname or "").lower()
        if hostname not in LOOPBACK_HOSTS:
            raise ValueError(
                "Offline mode enforces a local loopback Ollama URL "
                f"({sorted(LOOPBACK_HOSTS)}), got host: {hostname!r}"
            )
        return cleaned

    @field_validator("default_model_profile")
    @classmethod
    def _validate_model_profile(cls, value: str) -> str:
        if value not in MODEL_PROFILES:
            raise ValueError(
                f"Unknown model profile {value!r}; expected one of {list(MODEL_PROFILES)}"
            )
        return value

    @field_validator("default_asr_profile")
    @classmethod
    def _validate_asr_profile(cls, value: str) -> str:
        if value not in ASR_PROFILES:
            raise ValueError(
                f"Unknown ASR profile {value!r}; expected one of {list(ASR_PROFILES)}"
            )
        return value

    @model_validator(mode="after")
    def _resolve_data_dir_paths(self) -> Settings:
        if self.data_dir is not None:
            if "db_path" not in self.model_fields_set:
                self.db_path = self.data_dir / "summary.db"
            if "whisper_cache_dir" not in self.model_fields_set:
                self.whisper_cache_dir = self.data_dir / "whisper_cache"
        return self

    def get_asr_profile(self, profile_id: str | None = None) -> ASRProfileSpec:
        key = profile_id or self.default_asr_profile
        if key not in ASR_PROFILES:
            raise ValueError(
                f"Unknown ASR profile {key!r}; expected one of {list(ASR_PROFILES)}"
            )
        return ASR_PROFILES[key]

    def get_model_profile(self, profile_id: str | None = None) -> ModelProfileSpec:
        key = profile_id or self.default_model_profile
        if key not in MODEL_PROFILES:
            raise ValueError(
                f"Unknown model profile {key!r}; expected one of {list(MODEL_PROFILES)}"
            )
        return MODEL_PROFILES[key]

    def resolve_model(
        self,
        profile_id: str | None = None,
        model_name_override: str | None = None,
    ) -> tuple[str, int, bool]:
        """Return ``(model_name, num_ctx, disable_thinking_for_json)``."""
        profile = self.get_model_profile(profile_id)
        model_name = model_name_override.strip() if model_name_override else profile.model_name
        disable_thinking = (
            profile.disable_thinking_for_json
            if not model_name_override
            else any(m in model_name.lower() for m in ("qwen3", "deepseek-r1", "qwq"))
        )
        return model_name, profile.num_ctx, disable_thinking

    def resolve_model_num_gpu(
        self,
        profile_id: str | None = None,
        model_name_override: str | None = None,
    ) -> int | None:
        """Return the safe ``num_gpu`` GPU-layer offload count for the resolved model.

        Returns ``99`` for ``fast_4gb`` (unlocking 37/37 GPU layers on 4 GB VRAM GPUs)
        unless overridden to a different/larger model.
        """
        profile = self.get_model_profile(profile_id)
        override = model_name_override.strip() if model_name_override else ""
        if not override or override.lower() == profile.model_name.lower():
            return profile.num_gpu
        for spec in MODEL_PROFILES.values():
            if spec.model_name.lower() == override.lower():
                return spec.num_gpu
        return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings (call ``get_settings.cache_clear()`` in tests if needed)."""
    return Settings()
