"""FastAPI application factory with loopback-only CORS, SQLite lifespan, and SPA static serving."""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import signal
import sys
import tempfile
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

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

logger = logging.getLogger(__name__)

_LOOPBACK_ORIGIN_REGEX = (
    r"^(?:https?://(?:127\.0\.0\.1|\[::1\]|localhost|tauri\.localhost)(?::\d+)?|"
    r"tauri://localhost)$"
)
_ALLOWED_HOSTNAMES = frozenset(
    {"127.0.0.1", "localhost", "[::1]", "testserver", "testclient"}
)
_DEFAULT_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def _is_valid_loopback_host_header(raw_host: str | None) -> bool:
    """Validate HTTP ``Host`` header against DNS rebinding attacks."""
    if not raw_host:
        return False
    value = raw_host.strip().lower()
    if not value or any(ch.isspace() or ch in "/@\\?" for ch in value):
        return False

    if value.startswith("["):
        end_bracket = value.find("]")
        if end_bracket == -1:
            return False
        hostname = value[: end_bracket + 1]
        rest = value[end_bracket + 1 :]
        if rest:
            if not rest.startswith(":") or not rest[1:].isdigit():
                return False
            port = int(rest[1:])
            if not (1 <= port <= 65535):
                return False
        return hostname in _ALLOWED_HOSTNAMES

    parts = value.split(":")
    if len(parts) > 2:
        return False
    hostname = parts[0]
    if len(parts) == 2:
        if not parts[1].isdigit():
            return False
        port = int(parts[1])
        if not (1 <= port <= 65535):
            return False
    return hostname in _ALLOWED_HOSTNAMES


class _LoopbackHostMiddleware(BaseHTTPMiddleware):
    """Reject requests whose ``Host`` header is not loopback (DNS rebinding guard)."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        host_header = request.headers.get("host")
        if not _is_valid_loopback_host_header(host_header):
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={
                    "detail": (
                        "Forbidden Host header; BriefLocal accepts loopback requests only."
                    )
                },
            )
        return await call_next(request)


class _AuthTokenMiddleware(BaseHTTPMiddleware):
    """Enforce ``BRIEFLOCAL_AUTH_TOKEN`` on ``/api/*`` when configured.

    Accepts matching ``X-BriefLocal-Token`` header or ``?token=`` query param (for SSE
    ``EventSource``), while exempting ``/api/health``, CORS preflight ``OPTIONS``, and
    static SPA assets.
    """

    def __init__(self, app: Any, *, token: str) -> None:
        super().__init__(app)
        self._token = token

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        path = request.url.path
        if (
            request.method == "OPTIONS"
            or path == "/api/health"
            or not (path == "/api" or path.startswith("/api/"))
        ):
            return await call_next(request)

        provided = (
            request.headers.get("x-brieflocal-token")
            or request.query_params.get("token")
            or ""
        )
        if not provided or not hmac.compare_digest(provided, self._token):
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Missing or invalid X-BriefLocal-Token."},
            )
        return await call_next(request)


def cleanup_orphaned_audio_tempfiles(temp_dir: Path | None = None) -> int:
    """Remove orphaned ``brieflocal_audio_*`` temporary files left by crashed runs."""
    target_dir = temp_dir or Path(tempfile.gettempdir())
    if not target_dir.is_dir():
        return 0
    removed = 0
    for candidate in target_dir.glob("brieflocal_audio_*"):
        if not candidate.is_file():
            continue
        try:
            candidate.unlink(missing_ok=True)
            removed += 1
        except OSError:
            continue
    return removed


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
    auth_token: str | None = None,
    shutdown_callback: Callable[[], None] | None = None,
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
    auth_token:
        Optional per-launch bearer token. When omitted, reads ``BRIEFLOCAL_AUTH_TOKEN`` from
        the environment; auth middleware is enabled only when a non-empty token is present.
    shutdown_callback:
        Optional callback invoked by ``POST /api/internal/shutdown`` (used by sidecar_entry).
    """
    resolved_settings = settings or get_settings()
    resolved_token = (
        auth_token.strip()
        if auth_token is not None
        else os.environ.get("BRIEFLOCAL_AUTH_TOKEN", "").strip()
    ) or None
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
        removed = cleanup_orphaned_audio_tempfiles()
        if removed:
            logger.info("Removed %d orphaned brieflocal_audio_* temp file(s) on startup.", removed)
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
        version="2.0.0",
        description="100% local, offline, role-personalized meeting minutes API.",
        lifespan=lifespan,
    )

    # Middleware execution order (outermost -> innermost):
    # 1. _LoopbackHostMiddleware (DNS rebinding protection)
    # 2. CORSMiddleware (handles preflight OPTIONS before auth check & attaches CORS headers)
    # 3. _AuthTokenMiddleware (enforces X-BriefLocal-Token / ?token= when configured)
    if resolved_token:
        app.add_middleware(_AuthTokenMiddleware, token=resolved_token)

    # Strictly loopback-only CORS (127.0.0.1 / localhost / [::1] / Tauri WebView)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=_LOOPBACK_ORIGIN_REGEX,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=[
            "Content-Type",
            "X-BriefLocal-Token",
            "Accept",
            "Cache-Control",
            "Last-Event-ID",
        ],
        expose_headers=["Content-Disposition"],
    )

    app.add_middleware(_LoopbackHostMiddleware)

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
    app.state.auth_token = resolved_token
    app.state.shutdown_callback = shutdown_callback

    # Internal graceful shutdown endpoint (active ONLY when BRIEFLOCAL_AUTH_TOKEN is set)
    @app.post("/api/internal/shutdown", include_in_schema=False)
    async def internal_shutdown(request: Request) -> dict[str, str]:
        if not getattr(request.app.state, "auth_token", None):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="API endpoint not found.",
            )
        callback = getattr(request.app.state, "shutdown_callback", None)
        if callable(callback):
            callback()
        else:
            sig = signal.SIGINT if sys.platform == "win32" else signal.SIGTERM
            loop = asyncio.get_running_loop()
            loop.call_later(0.05, signal.raise_signal, sig)
        return {"status": "shutting_down"}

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
