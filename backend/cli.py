"""Thin Typer CLI wrapping the local meeting minutes server and pipeline."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer
import uvicorn

from backend.app.asr import (
    ASRError,
    ASRProvider,
    FasterWhisperProvider,
    MockASRProvider,
    asr_result_to_parsed_transcript,
    is_audio_filename,
)
from backend.app.config import ASR_PROFILES, MODEL_PROFILES, Settings, get_settings
from backend.app.db.database import Database
from backend.app.db.repositories import MeetingRepository, RoleRepository
from backend.app.exporters import export_docx, export_json, export_markdown
from backend.app.llm.client import LLMClient, LLMError
from backend.app.llm.mock_client import MockLLMClient
from backend.app.llm.ollama_client import OllamaClient
from backend.app.models.schemas import ASRProfileId, PipelineConfig, ProgressEvent
from backend.app.parsers import parse_transcript

app = typer.Typer(
    name="summary",
    help="100% local, offline, role-personalized meeting minutes CLI.",
    no_args_is_help=True,
)


def _configure_stdio_utf8() -> None:
    """Safely reconfigure stdout/stderr to UTF-8 with errors='replace' on Windows."""
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


@app.callback()
def _cli_callback() -> None:
    _configure_stdio_utf8()


def _make_settings(
    db_path: Path | None = None,
    data_dir: Path | None = None,
) -> Settings:
    if db_path is not None and data_dir is not None:
        return Settings(data_dir=data_dir, db_path=db_path)
    if db_path is not None:
        return Settings(db_path=db_path)
    if data_dir is not None:
        return Settings(data_dir=data_dir)
    return get_settings()


def _build_asr(settings: Settings, *, mock: bool) -> ASRProvider:
    if mock:
        return MockASRProvider(cache_dir=settings.whisper_cache_dir)
    return FasterWhisperProvider(settings)


def _build_llm(settings: Settings, *, mock: bool) -> LLMClient:
    if mock:
        return MockLLMClient()
    default_profile = settings.get_model_profile()
    return OllamaClient(
        base_url=settings.ollama_base_url,
        default_model=default_profile.model_name,
        default_embedding_model=settings.embedding_model,
        default_num_ctx=default_profile.num_ctx,
        default_num_predict=settings.ollama_num_predict,
        default_num_gpu=default_profile.num_gpu,
        embed_num_gpu=settings.ollama_embed_num_gpu,
        chat_keep_alive=settings.ollama_chat_keep_alive,
        embed_keep_alive=settings.ollama_embed_keep_alive,
        timeout_sec=settings.ollama_timeout_sec,
        stream_read_timeout_sec=settings.ollama_stream_read_timeout_sec,
        embed_timeout_sec=settings.ollama_embed_timeout_sec,
    )


def _resolve_role_id(role_repo: RoleRepository, role_query: str) -> str:
    direct = role_repo.get_role(role_query)
    if direct is not None:
        return direct.id
    needle = role_query.strip().lower()
    for role in role_repo.list_roles():
        if role.name.strip().lower() == needle:
            return role.id
    available = ", ".join(r.id for r in role_repo.list_roles())
    raise typer.BadParameter(f"Unknown role {role_query!r}. Available role IDs: {available}")


@app.command()
def serve(
    port: Annotated[int, typer.Option("--port", "-p", help="Local loopback port.")] = 8000,
    reload: Annotated[bool, typer.Option("--reload", help="Enable Uvicorn auto-reload.")] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Optional persistent data directory for summary.db and whisper_cache.",
        ),
    ] = None,
) -> None:
    """Run the FastAPI server strictly bound to 127.0.0.1."""
    if data_dir is not None:
        resolved = data_dir.expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        os.environ["SUMMARY_DATA_DIR"] = str(resolved)
        get_settings.cache_clear()
        typer.echo(f"Using persistent data directory: {resolved}")
    typer.echo(f"Starting Summary server strictly on http://127.0.0.1:{port} (100% local/offline)")
    uvicorn.run(
        "backend.app.main:create_app",
        factory=True,
        host="127.0.0.1",
        port=port,
        reload=reload,
    )


@app.command()
def roles(
    db_path: Annotated[
        Path | None,
        typer.Option("--db-path", help="Optional custom SQLite database path."),
    ] = None,
) -> None:
    """List all available role profiles (built-in presets + custom roles)."""
    settings = _make_settings(db_path)
    db = Database(settings.db_path)
    db.init_db(seed_presets=True)
    role_list = RoleRepository(db).list_roles()

    typer.echo(f"Available role profiles ({len(role_list)}):")
    for role in role_list:
        kind = "preset" if role.is_preset else "custom"
        topics = ", ".join(role.focus_topics[:4])
        typer.echo(
            f"  - {role.id:<14} | {role.name:<28} | {kind:<6} | "
            f"detail={role.detail_level:<6} | max={role.max_bullets:<2} | focus: {topics}"
        )


@app.command()
def health(
    mock: Annotated[
        bool,
        typer.Option("--mock", help="Use deterministic MockLLMClient instead of local Ollama."),
    ] = False,
) -> None:
    """Check local Ollama availability and list installed models."""
    settings = get_settings()
    llm = _build_llm(settings, mock=mock)

    async def _check() -> tuple[bool, list[str]]:
        try:
            reachable = await llm.health_check()
            models = await llm.list_models() if reachable else []
            return reachable, models
        except LLMError:
            return False, []
        finally:
            if isinstance(llm, OllamaClient):
                await llm.aclose()

    reachable, installed = asyncio.run(_check())
    default_model = settings.get_model_profile().model_name
    status_label = "OK" if reachable else "DEGRADED (Ollama unreachable)"
    typer.echo(f"Status:          {status_label}")
    typer.echo(f"Ollama URL:      {settings.ollama_base_url}")
    typer.echo(f"Default model:   {default_model}")
    typer.echo(f"Embedding model: {settings.embedding_model}")
    if installed:
        typer.echo(f"Installed ({len(installed)}):")
        for name in installed:
            typer.echo(f"  - {name}")
    else:
        typer.echo("Installed (0):   none detected")

    if not reachable:
        raise typer.Exit(code=1)


@app.command()
def summarize(
    file: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True),
    ],
    role: Annotated[
        str,
        typer.Option("--role", "-r", help="Role profile ID or name (e.g. preset-pm)."),
    ] = "preset-pm",
    model_profile: Annotated[
        str,
        typer.Option("--model-profile", "-m", help="Configured local model profile."),
    ] = "fast_4gb",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output file path (.md, .docx, .json)."),
    ] = None,
    format: Annotated[
        Literal["md", "docx", "json"],
        typer.Option("--format", "-f", help="Export format: md, docx, or json."),
    ] = "md",
    language: Annotated[
        Literal["auto", "pl", "en"],
        typer.Option("--language", "-l", help="Output language: auto, pl, or en."),
    ] = "auto",
    deep_scan: Annotated[
        bool,
        typer.Option("--deep-scan", help="Enable Role Deep Scan for niche role-specific facts."),
    ] = False,
    baseline: Annotated[
        bool,
        typer.Option("--baseline", help="Use single-prompt baseline mode instead of Map-Reduce."),
    ] = False,
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Strict verification mode (drop unsupported bullets)."),
    ] = False,
    no_llm_verify: Annotated[
        bool,
        typer.Option("--no-llm-verify", help="Disable Stage 2 LLM faithfulness verification."),
    ] = False,
    mock: Annotated[
        bool,
        typer.Option("--mock", help="Run offline with deterministic MockLLMClient."),
    ] = False,
    title: Annotated[
        str | None,
        typer.Option("--title", help="Optional meeting title override."),
    ] = None,
    db_path: Annotated[
        Path | None,
        typer.Option("--db-path", help="Optional SQLite DB path for caching/storage."),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Optional persistent data directory for summary.db and whisper_cache.",
        ),
    ] = None,
    asr_profile: Annotated[
        ASRProfileId,
        typer.Option(
            "--asr-profile",
            help="Local Whisper ASR profile for audio/video files (small or large-v3-turbo).",
        ),
    ] = "small",
) -> None:
    """Parse a transcript or audio/video file, run the minutes pipeline, and export results."""
    if model_profile not in MODEL_PROFILES:
        raise typer.BadParameter(
            f"Unknown model profile {model_profile!r}; expected one of {list(MODEL_PROFILES)}."
        )
    if asr_profile not in ASR_PROFILES:
        raise typer.BadParameter(
            f"Unknown ASR profile {asr_profile!r}; expected one of {list(ASR_PROFILES)}."
        )
    if format == "docx" and output is None:
        raise typer.BadParameter("--output is required when --format is 'docx'.")

    settings = _make_settings(db_path=db_path, data_dir=data_dir)
    db = Database(settings.db_path)
    db.init_db(seed_presets=True)

    role_repo = RoleRepository(db)
    resolved_role_id = _resolve_role_id(role_repo, role)

    if is_audio_filename(file.name):
        asr = _build_asr(settings, mock=mock)

        def _on_asr_progress(processed: float, total: float) -> None:
            pct = (processed / total * 100.0) if total > 0 else 0.0
            typer.echo(
                f"[ASR {pct:5.1f}%] {int(processed)}s / {int(total)}s",
                err=True,
            )

        try:
            asr_result = asr.transcribe(
                file,
                profile=asr_profile,
                on_progress=_on_asr_progress,
            )
        except ASRError as exc:
            typer.echo(f"Error (ASR): {exc}", err=True)
            raise typer.Exit(code=1) from exc
        parsed = asr_result_to_parsed_transcript(asr_result)
    else:
        raw_bytes = file.read_bytes()
        parsed = parse_transcript(raw_bytes, filename=file.name)

    if not parsed.utterances:
        typer.echo("Error: No utterances found in input file.", err=True)
        raise typer.Exit(code=1)

    meeting_title = title.strip() if title and title.strip() else file.stem
    meeting = MeetingRepository(db).create_meeting(
        title=meeting_title,
        parsed=parsed,
        source_filename=file.name,
    )

    config = PipelineConfig(
        model_profile=model_profile,
        output_language=language,
        enable_deep_scan=deep_scan and not baseline,
        enable_llm_verification=not no_llm_verify and not baseline,
        strict_verification=strict and not baseline,
        mode="baseline" if baseline else "pipeline",
    )

    llm = _build_llm(settings, mock=mock)

    async def _run() -> tuple[str | bytes, str]:
        from backend.app.pipeline.orchestrator import PipelineOrchestrator

        orchestrator = PipelineOrchestrator(db=db, llm=llm, settings=settings)

        async def _on_progress(event: ProgressEvent) -> None:
            typer.echo(
                f"[{event.percent:5.1f}%] {event.stage}: {event.message}",
                err=True,
            )

        try:
            run_detail = await orchestrator.run_meeting_minutes(
                meeting_id=meeting.id,
                role_profile_id=resolved_role_id,
                config=config,
                on_progress=_on_progress,
            )
        finally:
            if isinstance(llm, OllamaClient):
                await llm.aclose()

        doc = run_detail.generated_minutes
        if format == "md":
            return export_markdown(doc, include_citations=True), run_detail.id
        if format == "docx":
            return export_docx(doc), run_detail.id
        return export_json(doc, metrics=run_detail.metrics), run_detail.id

    try:
        exported, run_id = asyncio.run(_run())
    except LLMError as exc:
        typer.echo(f"Error (LLM): {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except ASRError as exc:
        typer.echo(f"Error (ASR): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(exported, bytes):
            output.write_bytes(exported)
        else:
            output.write_text(exported, encoding="utf-8")
        typer.echo(f"Exported ({format}) run {run_id} -> {output}", err=True)
    else:
        assert isinstance(exported, str)
        typer.echo(exported)


if __name__ == "__main__":
    app()
