"""FastAPI application factory with loopback-only CORS, SQLite lifespan, and SPA static serving."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.jobs import JobManager
from backend.app.api.routes import router as api_router
from backend.app.asr.provider import ASRProvider
from backend.app.asr.whisper_provider import FasterWhisperProvider
from backend.app.config import Settings, get_settings
from backend.app.db.database import Database
from backend.app.db.repositories import (
    AppSettingsRepository,
    GlossaryRepository,
    MeetingRepository,
    MinutesRunRepository,
    RoleRepository,
)
from backend.app.hardware import detect_hardware
from backend.app.llm.client import LLMClient
from backend.app.llm.ollama_client import OllamaClient
from backend.app.models.schemas import DetectedHardware

_LOOPBACK_ORIGIN_REGEX = (
    r"^(?:https?://(?:127\.0\.0\.1|\[::1\]|(?:[a-zA-Z0-9-]+\.)*localhost)(?::\d+)?|"
    r"tauri://localhost)$"
)
_DEFAULT_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def _build_orchestrator(
    db: Database,
    llm: LLMClient,
    settings: Settings,
    *,
    detected_hardware: DetectedHardware | None = None,
    app_settings: AppSettingsRepository | None = None,
) -> object:
    from backend.app.pipeline.orchestrator import PipelineOrchestrator

    return PipelineOrchestrator(
        db=db,
        llm=llm,
        settings=settings,
        detected_hardware=detected_hardware,
        app_settings=app_settings,
    )


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
    asr_provider: ASRProvider | None = None,
    *,
    detected_hardware: DetectedHardware | None = None,
    frontend_dist: Path | None = None,
    init_db_on_create: bool = True,
) -> FastAPI:
    """Create and configure the local-only FastAPI application.

    Parameters
    ----------
    settings:
        Optional ``Settings`` instance (defaults to ``get_settings()``).
    llm_client:
        Optional ``LLMClient`` implementation (inject ``MockLLMClient`` in tests).
    asr_provider:
        Optional ``ASRProvider`` implementation (inject ``MockASRProvider`` in tests).
    frontend_dist:
        Optional path to built Vite assets (defaults to ``<repo>/frontend/dist``).
    init_db_on_create:
        When ``True``, initialize SQLite schema & preset roles immediately in addition to
        lifespan startup so synchronous tests without lifespan context still work cleanly.
    """
    resolved_settings = settings or get_settings()
    db = Database(resolved_settings.db_path)

    owns_llm = llm_client is None
    if llm_client is None:
        default_profile = resolved_settings.get_model_profile()
        resolved_llm: LLMClient = OllamaClient(
            base_url=resolved_settings.ollama_base_url,
            default_model=default_profile.model_name,
            default_embedding_model=resolved_settings.embedding_model,
            default_num_ctx=default_profile.num_ctx,
            default_num_predict=resolved_settings.ollama_num_predict,
            default_num_gpu=default_profile.num_gpu,
            embed_num_gpu=resolved_settings.ollama_embed_num_gpu,
            chat_keep_alive=resolved_settings.ollama_chat_keep_alive,
            embed_keep_alive=resolved_settings.ollama_embed_keep_alive,
            timeout_sec=resolved_settings.ollama_timeout_sec,
            stream_read_timeout_sec=resolved_settings.ollama_stream_read_timeout_sec,
            embed_timeout_sec=resolved_settings.ollama_embed_timeout_sec,
        )
    else:
        resolved_llm = llm_client

    resolved_asr: ASRProvider = (
        asr_provider
        if asr_provider is not None
        else FasterWhisperProvider(resolved_settings)
    )

    if init_db_on_create:
        db.init_db(seed_presets=True)

    resolved_hardware = (
        detected_hardware if detected_hardware is not None else detect_hardware()
    )
    app_settings_repo = AppSettingsRepository(db)
    orchestrator = _build_orchestrator(
        db,
        resolved_llm,
        resolved_settings,
        detected_hardware=resolved_hardware,
        app_settings=app_settings_repo,
    )
    job_manager = JobManager(orchestrator=orchestrator)  # type: ignore[arg-type]

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.db.init_db(seed_presets=True)
        try:
            yield
        finally:
            await app.state.job_manager.shutdown()
            download_tasks = list(app.state.asr_download_tasks)
            for task in download_tasks:
                task.cancel()
            if download_tasks:
                await asyncio.gather(*download_tasks, return_exceptions=True)
            if owns_llm and isinstance(resolved_llm, OllamaClient):
                await resolved_llm.aclose()

    app = FastAPI(
        title="Summary — Local Personalized Meeting Minutes",
        version="0.2.0",
        description="100% local, offline, role-personalized meeting minutes API.",
        lifespan=lifespan,
    )

    # Strictly loopback-only CORS (localhost / 127.0.0.1 / [::1] / Tauri local WebView)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=_LOOPBACK_ORIGIN_REGEX,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition"],
    )

    # Shared app state (no global mutable singletons across test instances)
    app.state.settings = resolved_settings
    app.state.db = db
    app.state.llm = resolved_llm
    app.state.asr = resolved_asr
    app.state.asr_download_tasks: set[asyncio.Task[Any]] = set()
    app.state.orchestrator = orchestrator
    app.state.job_manager = job_manager
    app.state.role_repo = RoleRepository(db)
    app.state.glossary_repo = GlossaryRepository(db)
    app.state.meeting_repo = MeetingRepository(db)
    app.state.run_repo = MinutesRunRepository(db)
    app.state.app_settings_repo = app_settings_repo
    app.state.detected_hardware = resolved_hardware

    # REST + SSE API routes under /api/*
    app.include_router(api_router)

    # Serve built frontend SPA when frontend/dist exists (never colliding with /api/*)
    dist_dir = (frontend_dist or _DEFAULT_FRONTEND_DIST).resolve()
    index_html = dist_dir / "index.html"
    if dist_dir.is_dir() and index_html.is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="API endpoint not found.",
                )
            if full_path:
                candidate = (dist_dir / full_path).resolve()
                if candidate.is_relative_to(dist_dir) and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(index_html)

    return app


app = create_app(init_db_on_create=False)
