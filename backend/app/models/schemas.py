"""Shared Pydantic v2 schemas for the meeting minutes application."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

SourceFormat = Literal["txt", "vtt", "srt", "docx", "paste", "audio"]
ASRProfileId = Literal["small", "large-v3-turbo"]
HardwareTier = Literal["cpu_igpu", "gpu_4gb", "gpu_6_8gb", "gpu_12gb_plus"]
HardwareOverride = Literal["auto", "cpu_igpu", "gpu_4gb", "gpu_6_8gb", "gpu_12gb_plus"]
SpeedMode = Literal["fast", "thorough"]
DetectedLanguage = Literal["pl", "en", "mixed"]
OutputLanguageOption = Literal["auto", "pl", "en"]
ResolvedOutputLanguage = Literal["pl", "en"]
FactType = Literal[
    "decision",
    "action_item",
    "risk",
    "open_question",
    "metric",
    "discussion_point",
]
VerificationStatus = Literal["supported", "partial", "unsupported", "unverified"]
InclusionReason = Literal["global_quota", "role_quota", "both", "manual"]
DetailLevel = Literal["low", "medium", "high"]
FactScope = Literal["base", "role_deep_scan"]
PipelineMode = Literal["pipeline", "baseline"]


class Utterance(BaseModel):
    """Single normalized speaker turn anchored to character offsets in canonical_text."""

    utterance_code: str
    seq_index: int
    speaker: str
    start_sec: float | None = None
    end_sec: float | None = None
    start_char: int
    end_char: int
    text: str


class ParsedTranscript(BaseModel):
    """Normalized meeting transcript produced by Stage 1 parsers."""

    source_format: SourceFormat
    detected_language: DetectedLanguage
    canonical_text: str
    utterances: list[Utterance]


class Chunk(BaseModel):
    """Utterance-aligned transcript chunk produced by Stage 2 chunking."""

    chunk_index: int
    utterance_codes: list[str]
    text: str
    token_estimate: int


class ExtractedFact(BaseModel):
    """Structured fact extracted in Stage 3 (Map) or Role Deep Scan and cached in SQLite."""

    id: str
    scope: FactScope = "base"
    role_hash: str | None = None
    fact_type: FactType
    content: str
    owner: str | None = None
    deadline: str | None = None
    topic_tags: list[str] = Field(default_factory=list)
    utterance_codes: list[str]
    quote: str = ""
    base_global_importance: float = Field(default=0.5, ge=0.0, le=1.0)


class SourceSpan(BaseModel):
    """Resolved citation span pointing into a transcript utterance."""

    utterance_code: str
    speaker: str
    start_sec: float | None = None
    end_sec: float | None = None
    start_char: int
    end_char: int
    quote: str = ""


class BulletItem(BaseModel):
    """Single synthesized bullet with scoring provenance, citations, and verification state."""

    id: str
    text: str
    fact_type: FactType
    topic_tags: list[str] = Field(default_factory=list)
    utterance_codes: list[str] = Field(default_factory=list)
    source_spans: list[SourceSpan] = Field(default_factory=list)
    global_importance: float = 0.0
    role_relevance: float = 0.0
    inclusion_reason: InclusionReason = "global_quota"
    verification_status: VerificationStatus = "unverified"
    verification_note: str | None = None
    is_deep_scan: bool = False


class ActionItem(BulletItem):
    """Structured action item extending BulletItem with owner, task, and deadline."""

    fact_type: FactType = "action_item"
    owner: str | None = None
    task: str = ""
    deadline: str | None = None


class MinutesDocument(BaseModel):
    """Final 6-section personalized meeting minutes document."""

    meeting_title: str
    role_name: str
    output_language: ResolvedOutputLanguage
    executive_summary: str
    for_you: list[BulletItem] = Field(default_factory=list)
    decisions: list[BulletItem] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    risks_and_questions: list[BulletItem] = Field(default_factory=list)
    other_topics: list[BulletItem] = Field(default_factory=list)


class RoleProfileCreate(BaseModel):
    """Payload for creating a custom role profile."""

    name: str = Field(min_length=1, max_length=120)
    focus_topics: list[str] = Field(min_length=1)
    deprioritize: list[str] = Field(default_factory=list)
    always_include: list[FactType] = Field(default_factory=lambda: ["decision", "action_item"])
    detail_level: DetailLevel = "medium"
    max_bullets: int = Field(default=12, ge=1, le=50)


class RoleProfileUpdate(BaseModel):
    """Partial update payload for an existing role profile."""

    name: str | None = Field(default=None, min_length=1, max_length=120)
    focus_topics: list[str] | None = None
    deprioritize: list[str] | None = None
    always_include: list[FactType] | None = None
    detail_level: DetailLevel | None = None
    max_bullets: int | None = Field(default=None, ge=1, le=50)


class RoleProfile(BaseModel):
    """Persisted role profile (built-in preset or user-defined)."""

    id: str
    name: str
    is_preset: bool = False
    focus_topics: list[str]
    deprioritize: list[str] = Field(default_factory=list)
    always_include: list[FactType] = Field(default_factory=lambda: ["decision", "action_item"])
    detail_level: DetailLevel = "medium"
    max_bullets: int = Field(default=12, ge=1, le=50)
    updated_at: datetime | None = None


class GlossaryTermCreate(BaseModel):
    """Payload for creating a global or ad-hoc glossary entry."""

    term: str = Field(min_length=1, max_length=120)
    expansion: str = Field(min_length=1, max_length=500)
    category: str = "general"
    notes: str = ""


class GlossaryTermUpdate(BaseModel):
    """Partial update payload for a glossary entry."""

    term: str | None = Field(default=None, min_length=1, max_length=120)
    expansion: str | None = Field(default=None, min_length=1, max_length=500)
    category: str | None = None
    notes: str | None = None


class GlossaryTerm(BaseModel):
    """Persisted domain glossary entry."""

    id: str
    term: str
    expansion: str
    category: str = "general"
    notes: str = ""


class PipelineConfig(BaseModel):
    """Per-run pipeline configuration options."""

    model_profile: str = "fast_4gb"
    model_name: str | None = None
    output_language: OutputLanguageOption = "auto"
    enable_deep_scan: bool = False
    enable_llm_verification: bool = True
    strict_verification: bool = False
    enable_llm_scoring: bool = True
    enable_embeddings: bool = True
    fast_synthesis: bool = True
    selective_llm_verification: bool = True
    force_reextract: bool = False
    mode: PipelineMode = "pipeline"


class GenerateMinutesRequest(PipelineConfig):
    """Request body for ``POST /api/meetings/{id}/generate``."""

    role_profile_id: str


class ProgressEvent(BaseModel):
    """Server-Sent Event payload streamed during pipeline execution."""

    stage: str
    message: str
    current: int = 0
    total: int = 0
    percent: float = 0.0
    status: Literal["running", "completed", "failed"] = "running"
    run_id: str | None = None
    meeting_id: str | None = None
    error: str | None = None


class MinutesRunSummary(BaseModel):
    """Lightweight summary of a persisted minutes generation run."""

    id: str
    meeting_id: str
    role_profile_id: str
    role_name: str = ""
    mode: PipelineMode = "pipeline"
    model_name: str | None = None
    has_edits: bool = False
    created_at: datetime
    updated_at: datetime


class MinutesRunDetail(BaseModel):
    """Full persisted minutes run including generated and optional user-edited documents."""

    id: str
    meeting_id: str
    role_profile_id: str
    role_name: str = ""
    config: PipelineConfig
    generated_minutes: MinutesDocument
    edited_minutes: MinutesDocument | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class MeetingSummary(BaseModel):
    """Lightweight summary of a stored meeting for history lists."""

    id: str
    title: str
    source_filename: str | None = None
    source_format: SourceFormat
    detected_language: DetectedLanguage
    utterance_count: int = 0
    run_count: int = 0
    extraction_model: str | None = None
    created_at: datetime


class MeetingDetail(BaseModel):
    """Full stored meeting including canonical transcript, utterances, and previous runs."""

    id: str
    title: str
    source_filename: str | None = None
    source_format: SourceFormat
    detected_language: DetectedLanguage
    canonical_text: str
    utterances: list[Utterance] = Field(default_factory=list)
    adhoc_glossary: list[GlossaryTermCreate] = Field(default_factory=list)
    extraction_model: str | None = None
    created_at: datetime
    runs: list[MinutesRunSummary] = Field(default_factory=list)


class RoleComparisonResponse(BaseModel):
    """Side-by-side comparison of two role runs on the same meeting."""

    run_a: MinutesRunDetail
    run_b: MinutesRunDetail
    shared_utterance_codes: list[str] = Field(default_factory=list)
    only_a_bullets: list[BulletItem] = Field(default_factory=list)
    only_b_bullets: list[BulletItem] = Field(default_factory=list)


class ModelProfileInfo(BaseModel):
    """Public metadata for a configured local model profile."""

    id: str
    label: str
    model_name: str
    description: str
    vram_hint: str
    num_ctx: int


class ModelsConfigResponse(BaseModel):
    """Response for ``GET /api/config/models``."""

    profiles: list[ModelProfileInfo]
    installed_models: list[str] = Field(default_factory=list)
    embedding_model: str


class HealthResponse(BaseModel):
    """Response for ``GET /api/health``."""

    status: Literal["ok", "degraded"] = "ok"
    ollama_reachable: bool = False
    installed_models: list[str] = Field(default_factory=list)
    default_model: str
    embedding_model: str


class ASRProfileInfo(BaseModel):
    """Public metadata and local download status for an ASR Whisper profile."""

    id: ASRProfileId
    label: str
    model_name: str
    size_hint: str
    description: str = ""
    downloaded: bool = False


class ASRStatusResponse(BaseModel):
    """Response for ``GET /api/asr/status``."""

    available: bool
    active_device: Literal["cuda", "cpu"]
    default_profile: ASRProfileId
    cache_dir: str
    profiles: list[ASRProfileInfo]
    downloading_profile: ASRProfileId | None = None
    download_error: str | None = None


class ASRDownloadRequest(BaseModel):
    """Request payload for ``POST /api/asr/download``."""

    profile: ASRProfileId


class ASRDownloadResponse(BaseModel):
    """Response payload for ``POST /api/asr/download``."""

    status: Literal["already_downloaded", "started", "in_progress"]
    profile: ASRProfileId
    downloaded: bool


class DetectedHardware(BaseModel):
    """Detected local compute hardware capabilities (GPU, VRAM, unified RAM, CPU cores)."""

    tier: HardwareTier
    gpu_name: str | None = None
    gpu_vendor: str | None = None
    is_integrated: bool = False
    is_apple_silicon: bool = False
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    ram_total_gb: float = 0.0
    cpu_cores: int = 1


class HardwareTuning(BaseModel):
    """Effective runtime tuning parameters resolved for the active hardware tier."""

    tier: HardwareTier
    label: str
    chat_num_ctx: int
    chunk_target_tokens: int
    embed_num_gpu: int | None = None
    chat_num_thread: int | None = None
    recommended_model_profile: str
    recommended_speed_mode: SpeedMode
    recommended_asr_profile: ASRProfileId


class HardwareStatusResponse(BaseModel):
    """Response for ``GET/PUT /api/hardware`` and ``POST /api/hardware/refresh``."""

    detected: DetectedHardware
    override: HardwareOverride
    effective_tier: HardwareTier
    tuning: HardwareTuning


class HardwareUpdateRequest(BaseModel):
    """Request body for ``PUT /api/hardware``."""

    override: HardwareOverride
