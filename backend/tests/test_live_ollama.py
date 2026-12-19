"""Optional live local Ollama end-to-end smoke tests (skipped unless RUN_LIVE_OLLAMA=1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.config import Settings
from backend.app.db import Database, MeetingRepository
from backend.app.llm import OllamaClient
from backend.app.models.schemas import MinutesDocument, PipelineConfig
from backend.app.parsers import parse_transcript

SAMPLE_PONGLISH_TRANSCRIPT = "\n".join(
    [
        "[00:00:05] Anna: Cześć, robimy szybki sync przed releasem API v2 w piątek.",
        (
            "[00:00:18] Marek: Endpoint /v2/orders jest gotowy, ale mamy ryzyko opóźnień "
            "na stagingu przez brak indeksów w PostgreSQL."
        ),
        (
            "[00:00:34] Anna: OK, decyzja: przesuwamy wdrożenie na produkcję na poniedziałek "
            "20 maja, żeby zrobić pełne testy obciążeniowe."
        ),
        "[00:00:49] Marek: Super, dodam brakujące indeksy i odpalę load testy do czwartku.",
        (
            "[00:01:02] Kasia: Klient Acme musi dostać dziś nowy harmonogram, "
            "bo ma w kontrakcie SLA na 99.9%."
        ),
        "[00:01:18] Anna: Kasia, proszę wyślij maila do Acme dzisiaj do 16:00.",
    ]
)


def _collect_all_bullets(doc: MinutesDocument) -> list:
    return [
        *doc.for_you,
        *doc.decisions,
        *doc.action_items,
        *doc.risks_and_questions,
        *doc.other_topics,
    ]


@pytest.mark.live_ollama
@pytest.mark.asyncio
async def test_live_ollama_health_and_end_to_end_cache_hit(tmp_path: Path) -> None:
    """Verify local Ollama (qwen3:4b + bge-m3) generates grounded minutes and hits SQLite cache."""
    from backend.app.pipeline.orchestrator import PipelineOrchestrator

    settings = Settings(_env_file=None, db_path=tmp_path / "live_ollama.db")
    async with OllamaClient(
        base_url=settings.ollama_base_url,
        default_model="qwen3:4b",
        default_embedding_model="bge-m3",
    ) as llm:
        reachable = await llm.health_check()
        assert reachable is True, "Local Ollama server must be running at http://127.0.0.1:11434"

        installed = await llm.list_models()
        assert any(m.startswith("qwen3:4b") for m in installed), f"qwen3:4b missing: {installed}"
        assert any(m.startswith("bge-m3") for m in installed), f"bge-m3 missing: {installed}"

        db = Database(settings.db_path)
        db.init_db(seed_presets=True)
        meeting_repo = MeetingRepository(db)

        parsed = parse_transcript(SAMPLE_PONGLISH_TRANSCRIPT, source_format="paste")
        meeting = meeting_repo.create_meeting(
            title="Live Ollama Smoke Sync",
            parsed=parsed,
            source_filename="smoke.txt",
        )

        orchestrator = PipelineOrchestrator(db=db, llm=llm, settings=settings)
        config = PipelineConfig(
            model_profile="fast_4gb",
            output_language="pl",
            enable_deep_scan=False,
            enable_llm_verification=False,
            enable_llm_scoring=False,
            enable_embeddings=True,
        )

        # First run (Developer role) populates base extraction cache in SQLite.
        run_dev = await orchestrator.run_meeting_minutes(
            meeting_id=meeting.id,
            role_profile_id="preset-dev",
            config=config,
        )
        assert isinstance(run_dev.generated_minutes, MinutesDocument)
        assert run_dev.generated_minutes.output_language == "pl"
        dev_bullets = _collect_all_bullets(run_dev.generated_minutes)
        assert len(dev_bullets) >= 1
        assert any(len(b.source_spans) > 0 for b in dev_bullets)
        assert meeting_repo.has_base_cache(meeting.id) is True

        # Second run (PM role) must reuse the cached base facts without re-extracting.
        run_pm = await orchestrator.run_meeting_minutes(
            meeting_id=meeting.id,
            role_profile_id="preset-pm",
            config=config,
        )
        assert isinstance(run_pm.generated_minutes, MinutesDocument)
        assert run_pm.metrics.get("cache_hit") is True
