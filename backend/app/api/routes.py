"""FastAPI REST and SSE route handlers."""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
import unicodedata
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ValidationError

from backend.app.asr.provider import (
    SUPPORTED_AUDIO_EXTENSIONS,
    ASRProvider,
    is_audio_filename,
)
from backend.app.config import ASR_PROFILES, MODEL_PROFILES, Settings
from backend.app.db.repositories import (
    AppSettingsRepository,
    GlossaryRepository,
    MeetingRepository,
    MinutesRunRepository,
    RoleRepository,
)
from backend.app.exporters import (
    export_docx,
    export_json,
    export_markdown,
    export_transcript_txt,
    export_transcript_vtt,
)
from backend.app.hardware import (
    HARDWARE_OVERRIDE_SETTING_KEY,
    VALID_HARDWARE_OVERRIDES,
    build_hardware_status,
    detect_hardware,
)
from backend.app.llm.client import LLMClient, LLMError
from backend.app.models.schemas import (
    ASRDownloadRequest,
    ASRDownloadResponse,
    ASRProfileId,
    ASRStatusResponse,
    BulletItem,
    DetectedHardware,
    GenerateMinutesRequest,
    GlossaryTerm,
    GlossaryTermCreate,
    GlossaryTermUpdate,
    HardwareOverride,
    HardwareStatusResponse,
    HardwareUpdateRequest,
    HealthResponse,
    MeetingDetail,
    MeetingSummary,
    MinutesDocument,
    MinutesRunDetail,
    ModelProfileInfo,
    ModelsConfigResponse,
    PipelineConfig,
    RoleComparisonResponse,
    RoleProfile,
    RoleProfileCreate,
    RoleProfileUpdate,
)
from backend.app.parsers import parse_transcript

from .jobs import JobManager

router = APIRouter(prefix="/api", tags=["api"])

MAX_TRANSCRIPT_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB for .txt/.vtt/.srt/.docx/pasted text
MAX_AUDIO_UPLOAD_BYTES = 1024 * 1024 * 1024  # 1 GB for audio/video recordings
_UPLOAD_READ_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks


class GenerateJobResponse(BaseModel):
    """Response payload for ``POST /api/meetings/{meeting_id}/generate``."""

    job_id: str


class CancelJobResponse(BaseModel):
    """Response payload for ``POST /api/jobs/{job_id}/cancel``."""

    job_id: str
    status: Literal["cancelled"] = "cancelled"


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _get_llm(request: Request) -> LLMClient:
    return request.app.state.llm


def _get_role_repo(request: Request) -> RoleRepository:
    return request.app.state.role_repo


def _get_glossary_repo(request: Request) -> GlossaryRepository:
    return request.app.state.glossary_repo


def _get_meeting_repo(request: Request) -> MeetingRepository:
    return request.app.state.meeting_repo


def _get_run_repo(request: Request) -> MinutesRunRepository:
    return request.app.state.run_repo


def _get_job_manager(request: Request) -> JobManager:
    return request.app.state.job_manager


def _get_orchestrator(request: Request) -> Any:
    return request.app.state.orchestrator


def _get_asr(request: Request) -> ASRProvider:
    return request.app.state.asr


def _get_app_settings_repo(request: Request) -> AppSettingsRepository:
    return request.app.state.app_settings_repo


def _get_detected_hardware(request: Request) -> DetectedHardware:
    return request.app.state.detected_hardware


def _resolve_hardware_override(request: Request) -> HardwareOverride:
    persisted = _get_app_settings_repo(request).get(HARDWARE_OVERRIDE_SETTING_KEY)
    if persisted in VALID_HARDWARE_OVERRIDES:
        return persisted  # type: ignore[return-value]
    fallback = _get_settings(request).hardware_override
    return fallback if fallback in VALID_HARDWARE_OVERRIDES else "auto"


def _parse_adhoc_glossary(raw: str | None) -> list[GlossaryTermCreate]:
    if raw is None or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid adhoc_glossary JSON: {exc}",
        ) from exc

    entries: list[GlossaryTermCreate] = []
    try:
        if isinstance(parsed, dict):
            for key, value in parsed.items():
                term = str(key).strip()
                expansion = str(value).strip()
                if term and expansion:
                    entries.append(GlossaryTermCreate(term=term, expansion=expansion))
        elif isinstance(parsed, list):
            for item in parsed:
                if not isinstance(item, dict):
                    raise ValueError("Each adhoc_glossary entry must be an object.")
                term = str(item.get("term", "")).strip()
                expansion = str(item.get("expansion", "")).strip()
                if not term and not expansion:
                    continue
                entries.append(
                    GlossaryTermCreate(
                        term=term,
                        expansion=expansion,
                        category=str(item.get("category") or "general"),
                        notes=str(item.get("notes") or ""),
                    )
                )
        else:
            raise ValueError("adhoc_glossary must be a JSON array or object.")
    except (ValidationError, ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid adhoc_glossary entry: {exc}",
        ) from exc

    return entries


def _decode_raw_text(raw_bytes: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1250", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _build_safe_slug(text: str, *, ascii_only: bool, max_len: int = 48) -> str:
    value = text.strip().lower()
    if ascii_only:
        value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
        value = re.sub(r"[^a-z0-9]+", "-", value).strip("-")
    else:
        value = re.sub(r"[^\w\-]+", "-", value, flags=re.UNICODE).strip("-_")
    return (value[:max_len].strip("-") or "minutes")


def _content_disposition(title: str, role_name: str, ext: str) -> str:
    ascii_title = _build_safe_slug(title, ascii_only=True)
    ascii_role = _build_safe_slug(role_name, ascii_only=True, max_len=24)
    utf8_title = _build_safe_slug(title, ascii_only=False)
    utf8_role = _build_safe_slug(role_name, ascii_only=False, max_len=24)
    ascii_name = f"{ascii_title}-{ascii_role}.{ext}"
    utf8_name = f"{utf8_title}-{utf8_role}.{ext}"
    return f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{quote(utf8_name)}'


def _all_doc_bullets(doc: MinutesDocument) -> list[BulletItem]:
    bullets: list[BulletItem] = []
    seen_ids: set[str] = set()
    for section in (
        doc.for_you,
        doc.decisions,
        doc.action_items,
        doc.risks_and_questions,
        doc.other_topics,
    ):
        for item in section:
            if item.id not in seen_ids:
                seen_ids.add(item.id)
                bullets.append(item)
    return bullets


def _compare_runs_fallback(
    run_a: MinutesRunDetail,
    run_b: MinutesRunDetail,
) -> RoleComparisonResponse:
    doc_a = run_a.edited_minutes or run_a.generated_minutes
    doc_b = run_b.edited_minutes or run_b.generated_minutes

    bullets_a = _all_doc_bullets(doc_a)
    bullets_b = _all_doc_bullets(doc_b)

    codes_a = {c for b in bullets_a for c in b.utterance_codes}
    codes_b = {c for b in bullets_b for c in b.utterance_codes}
    shared = sorted(codes_a & codes_b)
    shared_set = set(shared)

    only_a = [
        b
        for b in bullets_a
        if not b.utterance_codes or not (set(b.utterance_codes) & shared_set)
    ]
    only_b = [
        b
        for b in bullets_b
        if not b.utterance_codes or not (set(b.utterance_codes) & shared_set)
    ]
    return RoleComparisonResponse(
        run_a=run_a,
        run_b=run_b,
        shared_utterance_codes=shared,
        only_a_bullets=only_a,
        only_b_bullets=only_b,
    )


# ---------------------------------------------------------------------------
# Health & Model Config
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthResponse)
async def get_health(request: Request) -> HealthResponse:
    settings = _get_settings(request)
    llm = _get_llm(request)

    ollama_reachable = False
    installed_models: list[str] = []
    try:
        ollama_reachable = await llm.health_check()
        if ollama_reachable:
            installed_models = await llm.list_models()
    except LLMError:
        ollama_reachable = False
        installed_models = []

    default_model = settings.get_model_profile().model_name
    return HealthResponse(
        status="ok" if ollama_reachable else "degraded",
        ollama_reachable=ollama_reachable,
        installed_models=installed_models,
        default_model=default_model,
        embedding_model=settings.embedding_model,
    )


@router.get("/config/models", response_model=ModelsConfigResponse)
async def get_models_config(request: Request) -> ModelsConfigResponse:
    settings = _get_settings(request)
    llm = _get_llm(request)

    installed_models: list[str] = []
    try:
        if await llm.health_check():
            installed_models = await llm.list_models()
    except LLMError:
        installed_models = []

    profiles = [
        ModelProfileInfo(
            id=spec.id,
            label=spec.label,
            model_name=spec.model_name,
            description=spec.description,
            vram_hint=spec.vram_hint,
            num_ctx=spec.num_ctx,
        )
        for spec in MODEL_PROFILES.values()
    ]
    return ModelsConfigResponse(
        profiles=profiles,
        installed_models=installed_models,
        embedding_model=settings.embedding_model,
    )


# ---------------------------------------------------------------------------
# Hardware Detection & Adaptive Performance Profile
# ---------------------------------------------------------------------------


@router.get("/hardware", response_model=HardwareStatusResponse)
def get_hardware_status(request: Request) -> HardwareStatusResponse:
    detected = _get_detected_hardware(request)
    override = _resolve_hardware_override(request)
    return build_hardware_status(detected, override)


@router.put("/hardware", response_model=HardwareStatusResponse)
def update_hardware_override(
    payload: HardwareUpdateRequest,
    request: Request,
) -> HardwareStatusResponse:
    _get_app_settings_repo(request).set(HARDWARE_OVERRIDE_SETTING_KEY, payload.override)
    detected = _get_detected_hardware(request)
    return build_hardware_status(detected, payload.override)


@router.post("/hardware/refresh", response_model=HardwareStatusResponse)
async def refresh_hardware_status(request: Request) -> HardwareStatusResponse:
    refreshed = await asyncio.to_thread(detect_hardware)
    request.app.state.detected_hardware = refreshed
    orchestrator = getattr(request.app.state, "orchestrator", None)
    if orchestrator is not None and hasattr(orchestrator, "detected_hardware"):
        orchestrator.detected_hardware = refreshed
    override = _resolve_hardware_override(request)
    return build_hardware_status(refreshed, override)


# ---------------------------------------------------------------------------
# Local ASR (faster-whisper) Status & Model Downloads
# ---------------------------------------------------------------------------


@router.get("/asr/status", response_model=ASRStatusResponse)
def get_asr_status(request: Request) -> ASRStatusResponse:
    return _get_asr(request).get_status()


@router.post("/asr/download", response_model=ASRDownloadResponse)
async def download_asr_model(
    payload: ASRDownloadRequest,
    request: Request,
) -> ASRDownloadResponse:
    asr = _get_asr(request)
    if asr.is_model_downloaded(payload.profile):
        return ASRDownloadResponse(
            status="already_downloaded",
            profile=payload.profile,
            downloaded=True,
        )

    mark_started = getattr(asr, "mark_download_started", None)
    if callable(mark_started):
        transition = mark_started(payload.profile)
        if transition == "already_downloaded":
            return ASRDownloadResponse(
                status="already_downloaded",
                profile=payload.profile,
                downloaded=True,
            )
        if transition == "in_progress":
            return ASRDownloadResponse(
                status="in_progress",
                profile=payload.profile,
                downloaded=False,
            )
    else:
        current_status = asr.get_status()
        if current_status.downloading_profile is not None:
            return ASRDownloadResponse(
                status="in_progress",
                profile=payload.profile,
                downloaded=False,
            )

    def _clear_downloading_state() -> None:
        clear_fn = getattr(asr, "clear_downloading_profile", None)
        if callable(clear_fn):
            clear_fn(payload.profile)
            return
        if hasattr(asr, "_downloading_profile"):
            lock = getattr(asr, "_lock", None)
            if lock is not None:
                with lock:
                    if getattr(asr, "_downloading_profile", None) == payload.profile:
                        asr._downloading_profile = None
            elif getattr(asr, "_downloading_profile", None) == payload.profile:
                asr._downloading_profile = None

    async def _run_download() -> None:
        try:
            await asyncio.to_thread(asr.download_model, payload.profile)
        finally:
            _clear_downloading_state()

    tasks: set[asyncio.Task[Any]] = request.app.state.asr_download_tasks
    try:
        task = asyncio.create_task(
            _run_download(),
            name=f"asr-download-{payload.profile}",
        )
    except Exception:
        _clear_downloading_state()
        raise
    tasks.add(task)
    task.add_done_callback(tasks.discard)

    return ASRDownloadResponse(
        status="started",
        profile=payload.profile,
        downloaded=False,
    )


# ---------------------------------------------------------------------------
# Roles CRUD
# ---------------------------------------------------------------------------


@router.get("/roles", response_model=list[RoleProfile])
def list_roles(request: Request) -> list[RoleProfile]:
    return _get_role_repo(request).list_roles()


@router.post("/roles", response_model=RoleProfile, status_code=status.HTTP_201_CREATED)
def create_role(payload: RoleProfileCreate, request: Request) -> RoleProfile:
    return _get_role_repo(request).create_role(payload)


@router.post("/roles/reset-presets", response_model=list[RoleProfile])
def reset_role_presets(request: Request) -> list[RoleProfile]:
    return _get_role_repo(request).reset_presets()


@router.put("/roles/{role_id}", response_model=RoleProfile)
def update_role(role_id: str, payload: RoleProfileUpdate, request: Request) -> RoleProfile:
    updated = _get_role_repo(request).update_role(role_id, payload)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Role profile {role_id!r} not found.",
        )
    return updated


@router.delete("/roles/{role_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_role(role_id: str, request: Request) -> Response:
    deleted = _get_role_repo(request).delete_role(role_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Role profile {role_id!r} not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# Glossary CRUD
# ---------------------------------------------------------------------------


@router.get("/glossary", response_model=list[GlossaryTerm])
def list_glossary(request: Request) -> list[GlossaryTerm]:
    return _get_glossary_repo(request).list_terms()


@router.post("/glossary", response_model=GlossaryTerm, status_code=status.HTTP_201_CREATED)
def create_glossary_term(payload: GlossaryTermCreate, request: Request) -> GlossaryTerm:
    return _get_glossary_repo(request).create_term(payload)


@router.put("/glossary/{term_id}", response_model=GlossaryTerm)
def update_glossary_term(
    term_id: str,
    payload: GlossaryTermUpdate,
    request: Request,
) -> GlossaryTerm:
    updated = _get_glossary_repo(request).update_term(term_id, payload)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Glossary term {term_id!r} not found.",
        )
    return updated


@router.delete("/glossary/{term_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_glossary_term(term_id: str, request: Request) -> Response:
    deleted = _get_glossary_repo(request).delete_term(term_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Glossary term {term_id!r} not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# Meetings Upload & History
# ---------------------------------------------------------------------------


@router.get("/meetings", response_model=list[MeetingSummary])
def list_meetings(request: Request) -> list[MeetingSummary]:
    return _get_meeting_repo(request).list_meetings()


@router.post("/meetings/upload", response_model=MeetingDetail, status_code=status.HTTP_201_CREATED)
async def upload_meeting(
    request: Request,
    file: UploadFile | None = File(default=None),
    text: str | None = Form(default=None),
    title: str | None = Form(default=None),
    adhoc_glossary: str | None = Form(default=None),
) -> MeetingDetail:
    parsed_glossary = _parse_adhoc_glossary(adhoc_glossary)

    raw_bytes: bytes = b""
    source_filename: str | None = None
    if file is not None:
        source_filename = file.filename or None
        buf = bytearray()
        try:
            while True:
                chunk = await file.read(_UPLOAD_READ_CHUNK_BYTES)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > MAX_TRANSCRIPT_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            f"Transcript file exceeds maximum allowed size "
                            f"({MAX_TRANSCRIPT_UPLOAD_BYTES // (1024 * 1024)} MB)."
                        ),
                    )
        finally:
            await file.close()
        if len(buf) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded transcript file is empty.",
            )
        raw_bytes = bytes(buf)
    elif text is not None and len(text.encode("utf-8")) > MAX_TRANSCRIPT_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Pasted transcript exceeds maximum allowed size "
                f"({MAX_TRANSCRIPT_UPLOAD_BYTES // (1024 * 1024)} MB)."
            ),
        )

    raw_text: str | None = None
    try:
        if raw_bytes:
            parsed = parse_transcript(raw_bytes, filename=source_filename)
            raw_text = (
                parsed.canonical_text
                if parsed.source_format == "docx"
                else _decode_raw_text(raw_bytes)
            )
        elif text is not None and text.strip():
            parsed = parse_transcript(text, source_format="paste")
            raw_text = text
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide either a non-empty transcript file or pasted text.",
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse transcript: {exc}",
        ) from exc

    if not parsed.utterances:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No utterances could be parsed from the provided transcript.",
        )

    resolved_title = (
        title.strip()
        if title and title.strip()
        else (Path(source_filename).stem if source_filename else "Spotkanie bez tytułu")
    )

    return _get_meeting_repo(request).create_meeting(
        title=resolved_title,
        parsed=parsed,
        source_filename=source_filename,
        raw_text=raw_text,
        adhoc_glossary=parsed_glossary,
    )


@router.post("/meetings/from-audio", response_model=GenerateJobResponse)
async def create_meeting_from_audio(
    request: Request,
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    adhoc_glossary: str | None = Form(default=None),
    asr_profile: ASRProfileId = Form(default="small"),
    config_json: str = Form(...),
) -> GenerateJobResponse:
    source_filename = file.filename or None
    if not is_audio_filename(source_filename):
        supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported audio/video file format. Supported extensions: {supported}.",
        )

    if asr_profile not in ASR_PROFILES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown ASR profile {asr_profile!r}; expected one of {list(ASR_PROFILES)}.",
        )

    parsed_glossary = _parse_adhoc_glossary(adhoc_glossary)

    try:
        gen_request = GenerateMinutesRequest.model_validate_json(config_json)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid config_json payload: {exc}",
        ) from exc

    if _get_role_repo(request).get_role(gen_request.role_profile_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Role profile {gen_request.role_profile_id!r} not found.",
        )

    if gen_request.model_profile not in MODEL_PROFILES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unknown model profile {gen_request.model_profile!r}; "
                f"expected one of {list(MODEL_PROFILES)}."
            ),
        )

    suffix = Path(source_filename or "audio.wav").suffix.lower() or ".wav"
    temp_path: Path | None = None
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(
            prefix="brieflocal_audio_",
            suffix=suffix,
            delete=False,
        ) as tmp_file:
            temp_path = Path(tmp_file.name)
            while True:
                chunk = await file.read(_UPLOAD_READ_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_AUDIO_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            f"Audio/video file exceeds maximum allowed size "
                            f"({MAX_AUDIO_UPLOAD_BYTES // (1024 * 1024)} MB)."
                        ),
                    )
                tmp_file.write(chunk)
    except HTTPException:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded audio file: {exc}",
        ) from exc
    finally:
        await file.close()

    if total_bytes == 0 or temp_path is None:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio/video file is empty.",
        )

    resolved_title = (
        title.strip()
        if title and title.strip()
        else (Path(source_filename).stem if source_filename else "Nagranie spotkania")
    )
    config = PipelineConfig.model_validate(gen_request.model_dump(exclude={"role_profile_id"}))

    try:
        job_id = _get_job_manager(request).start_audio_job(
            audio_path=temp_path,
            source_filename=source_filename,
            title=resolved_title,
            adhoc_glossary=parsed_glossary,
            asr_profile=asr_profile,
            role_profile_id=gen_request.role_profile_id,
            config=config,
            asr_provider=_get_asr(request),
            meeting_repo=_get_meeting_repo(request),
        )
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return GenerateJobResponse(job_id=job_id)


@router.get("/meetings/{meeting_id}/transcript/export")
def export_meeting_transcript(
    meeting_id: str,
    request: Request,
    format: Literal["txt", "vtt"] = Query(default="txt"),
) -> Response:
    meeting = _get_meeting_repo(request).get_meeting(meeting_id)
    if meeting is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Meeting {meeting_id!r} not found.",
        )

    disposition = _content_disposition(meeting.title, "transcript", format)
    if format == "vtt":
        content_str = export_transcript_vtt(meeting.utterances)
        return Response(
            content=content_str.encode("utf-8"),
            media_type="text/vtt; charset=utf-8",
            headers={"Content-Disposition": disposition},
        )

    content_str = export_transcript_txt(meeting.utterances)
    return Response(
        content=content_str.encode("utf-8"),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": disposition},
    )


@router.get("/meetings/{meeting_id}", response_model=MeetingDetail)
def get_meeting(meeting_id: str, request: Request) -> MeetingDetail:
    detail = _get_meeting_repo(request).get_meeting(meeting_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Meeting {meeting_id!r} not found.",
        )
    return detail


@router.delete("/meetings/{meeting_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_meeting(meeting_id: str, request: Request) -> Response:
    deleted = _get_meeting_repo(request).delete_meeting(meeting_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Meeting {meeting_id!r} not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# Generation & Live SSE Stream
# ---------------------------------------------------------------------------


@router.post("/meetings/{meeting_id}/generate", response_model=GenerateJobResponse)
async def generate_minutes(
    meeting_id: str,
    payload: GenerateMinutesRequest,
    request: Request,
) -> GenerateJobResponse:
    if _get_meeting_repo(request).get_meeting(meeting_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Meeting {meeting_id!r} not found.",
        )
    if _get_role_repo(request).get_role(payload.role_profile_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Role profile {payload.role_profile_id!r} not found.",
        )
    if payload.model_profile not in MODEL_PROFILES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unknown model profile {payload.model_profile!r}; "
                f"expected one of {list(MODEL_PROFILES)}."
            ),
        )

    config = PipelineConfig.model_validate(payload.model_dump(exclude={"role_profile_id"}))
    job_id = _get_job_manager(request).start_job(
        meeting_id=meeting_id,
        role_profile_id=payload.role_profile_id,
        config=config,
    )
    return GenerateJobResponse(job_id=job_id)


@router.post("/jobs/{job_id}/cancel", response_model=CancelJobResponse)
async def cancel_job(job_id: str, request: Request) -> CancelJobResponse:
    job_manager = _get_job_manager(request)
    if not job_manager.cancel_job(job_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {job_id!r} not found.",
        )
    return CancelJobResponse(job_id=job_id, status="cancelled")


@router.get("/jobs/{job_id}/events")
async def stream_job_events(job_id: str, request: Request) -> StreamingResponse:
    job_manager = _get_job_manager(request)
    if not job_manager.has_job(job_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {job_id!r} not found.",
        )

    async def event_stream() -> AsyncIterator[str]:
        async for event in job_manager.subscribe_with_heartbeats(job_id):
            if event is None:
                yield ": ping\n\n"
            else:
                yield f"data: {event.model_dump_json()}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Runs, Manual Edits, Comparison & Export
# ---------------------------------------------------------------------------


@router.get("/runs/{run_id}", response_model=MinutesRunDetail)
def get_run(run_id: str, request: Request) -> MinutesRunDetail:
    detail = _get_run_repo(request).get_run(run_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Minutes run {run_id!r} not found.",
        )
    return detail


@router.put("/runs/{run_id}/edited", response_model=MinutesRunDetail)
def save_edited_minutes(
    run_id: str,
    payload: MinutesDocument,
    request: Request,
) -> MinutesRunDetail:
    updated = _get_run_repo(request).save_edited_minutes(run_id, payload)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Minutes run {run_id!r} not found.",
        )
    return updated


@router.delete("/runs/{run_id}/edited", response_model=MinutesRunDetail)
def clear_edited_minutes(run_id: str, request: Request) -> MinutesRunDetail:
    updated = _get_run_repo(request).clear_edited_minutes(run_id)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Minutes run {run_id!r} not found.",
        )
    return updated


@router.get("/meetings/{meeting_id}/compare", response_model=RoleComparisonResponse)
def compare_meeting_runs(
    meeting_id: str,
    request: Request,
    run_a: str = Query(..., min_length=1),
    run_b: str = Query(..., min_length=1),
) -> RoleComparisonResponse:
    if _get_meeting_repo(request).get_meeting(meeting_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Meeting {meeting_id!r} not found.",
        )

    run_repo = _get_run_repo(request)
    detail_a = run_repo.get_run(run_a)
    if detail_a is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Minutes run {run_a!r} not found.",
        )
    detail_b = run_repo.get_run(run_b)
    if detail_b is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Minutes run {run_b!r} not found.",
        )

    if detail_a.meeting_id != meeting_id or detail_b.meeting_id != meeting_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Both runs must belong to the requested meeting.",
        )

    orchestrator = _get_orchestrator(request)
    if hasattr(orchestrator, "compare_runs"):
        return orchestrator.compare_runs(detail_a, detail_b)
    return _compare_runs_fallback(detail_a, detail_b)


@router.get("/runs/{run_id}/export")
def export_run(
    run_id: str,
    request: Request,
    format: Literal["md", "docx", "json"] = Query(default="md"),
    use_edited: bool = Query(default=True),
    include_citations: bool = Query(default=True),
) -> Response:
    run = _get_run_repo(request).get_run(run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Minutes run {run_id!r} not found.",
        )

    doc = (
        run.edited_minutes
        if (use_edited and run.edited_minutes is not None)
        else run.generated_minutes
    )
    disposition = _content_disposition(doc.meeting_title, doc.role_name, format)

    if format == "md":
        content_str = export_markdown(doc, include_citations=include_citations)
        return Response(
            content=content_str.encode("utf-8"),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": disposition},
        )
    if format == "docx":
        content_bytes = export_docx(doc)
        return Response(
            content=content_bytes,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": disposition},
        )

    json_str = export_json(doc, metrics=run.metrics)
    return Response(
        content=json_str.encode("utf-8"),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": disposition},
    )
