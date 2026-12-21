"""Unit tests for backend core: config, Pydantic schemas, SQLite DB/repos, and LLM clients."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pytest
from pydantic import BaseModel, Field, ValidationError

from backend.app.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MODEL_PROFILE,
    MODEL_PROFILES,
    Settings,
)
from backend.app.db import (
    PRESET_ROLE_IDS,
    PRESET_ROLES,
    Database,
    GlossaryRepository,
    MeetingRepository,
    MinutesRunRepository,
    RoleRepository,
    compute_role_hash,
    decode_embedding,
    encode_embedding,
)
from backend.app.llm import (
    LLMClient,
    LLMConnectionError,
    LLMValidationError,
    MockLLMClient,
    OllamaClient,
    deterministic_hash_embedding,
    extract_json_payload,
    strip_thinking_tags,
)
from backend.app.models.schemas import (
    ActionItem,
    BulletItem,
    Chunk,
    ExtractedFact,
    GenerateMinutesRequest,
    GlossaryTermCreate,
    GlossaryTermUpdate,
    MeetingDetail,
    MinutesDocument,
    ParsedTranscript,
    PipelineConfig,
    ProgressEvent,
    RoleComparisonResponse,
    RoleProfileCreate,
    RoleProfileUpdate,
    SourceSpan,
    Utterance,
)

# ---------------------------------------------------------------------------
# 1. Configuration & offline guard tests
# ---------------------------------------------------------------------------


def test_settings_defaults_and_model_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SUMMARY_DB_PATH", raising=False)
    monkeypatch.delenv("SUMMARY_OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("SUMMARY_HOST", raising=False)

    settings = Settings(_env_file=None)
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.db_path == Path("data/summary.db")
    assert settings.default_model_profile == DEFAULT_MODEL_PROFILE == "fast_4gb"
    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL == "bge-m3"

    # Required scoring weights
    assert settings.w_heur == 0.5
    assert settings.w_llm_global == 0.5
    assert settings.w_emb == 0.5
    assert settings.w_llm_role == 0.5
    assert settings.deprioritize_lambda == 0.35
    assert settings.global_threshold == 0.72
    assert settings.role_threshold == 0.55
    assert settings.dedup_sim_threshold == 0.84
    assert settings.dedup_auto_merge_threshold == 0.93

    # Required 3 model profiles
    assert MODEL_PROFILES["fast_4gb"].model_name == "qwen3:4b"
    assert MODEL_PROFILES["fast_4gb"].num_ctx == 4096
    assert MODEL_PROFILES["fast_4gb"].num_gpu == 99
    assert (
        MODEL_PROFILES["polish_7b"].model_name
        == "hf.co/speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF:Q4_K_M"
    )
    assert MODEL_PROFILES["polish_7b"].num_ctx == 4096
    assert MODEL_PROFILES["polish_7b"].num_gpu is None
    assert MODEL_PROFILES["quality_8b"].model_name == "qwen3:8b"
    assert MODEL_PROFILES["quality_8b"].num_ctx == 6144
    assert MODEL_PROFILES["quality_8b"].num_gpu is None

    # Performance offload & keep_alive settings
    assert settings.ollama_embed_num_gpu == 0
    assert settings.ollama_chat_keep_alive == "15m"
    assert settings.ollama_embed_keep_alive == "10m"
    assert settings.use_llm_reduce_merge is False
    assert settings.chunk_overlap_utterances == 2

    model_name, num_ctx, disable_think = settings.resolve_model("fast_4gb")
    assert (model_name, num_ctx, disable_think) == ("qwen3:4b", 4096, True)
    assert settings.resolve_model_num_gpu("fast_4gb") == 99
    assert settings.resolve_model_num_gpu("fast_4gb", "qwen3:4b") == 99
    assert settings.resolve_model_num_gpu("fast_4gb", "qwen3:8b") is None
    assert settings.resolve_model_num_gpu("fast_4gb", "custom-7b:latest") is None
    assert settings.resolve_model_num_gpu("polish_7b") is None
    assert settings.resolve_model_num_gpu("quality_8b") is None

    override_name, override_ctx, override_think = settings.resolve_model(
        "quality_8b", "bielik:latest"
    )
    assert (override_name, override_ctx, override_think) == ("bielik:latest", 6144, False)


def test_settings_env_override_and_offline_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    custom_db = tmp_path / "custom.db"
    monkeypatch.setenv("SUMMARY_DB_PATH", str(custom_db))
    settings = Settings(_env_file=None)
    assert settings.db_path == custom_db

    with pytest.raises(ValidationError):
        Settings(_env_file=None, host="0.0.0.0")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, ollama_base_url="https://api.openai.com")

    with pytest.raises(ValueError):
        OllamaClient(base_url="http://192.168.1.50:11434")


# ---------------------------------------------------------------------------
# 2. Shared Pydantic v2 schema contract tests
# ---------------------------------------------------------------------------


def test_shared_pydantic_schemas_roundtrip() -> None:
    utt = Utterance(
        utterance_code="U001",
        seq_index=0,
        speaker="Anna",
        start_sec=12.5,
        end_sec=18.0,
        start_char=0,
        end_char=54,
        text="Zatwierdzamy wdrożenie API v2 na piątek.",
    )
    parsed = ParsedTranscript(
        source_format="vtt",
        detected_language="pl",
        canonical_text="[U001] [00:00:12] Anna: Zatwierdzamy wdrożenie API v2 na piątek.",
        utterances=[utt],
    )
    assert ParsedTranscript.model_validate_json(parsed.model_dump_json()) == parsed

    fact = ExtractedFact(
        id="f-1",
        fact_type="decision",
        content="Zatwierdzono wdrożenie API v2 na piątek.",
        topic_tags=["API", "terminy"],
        utterance_codes=["U001"],
        quote="Zatwierdzamy wdrożenie API v2 na piątek.",
        base_global_importance=0.9,
    )
    assert fact.scope == "base"
    assert fact.role_hash is None

    span = SourceSpan(
        utterance_code="U001",
        speaker="Anna",
        start_sec=12.5,
        end_sec=18.0,
        start_char=0,
        end_char=54,
        quote=utt.text,
    )
    action = ActionItem(
        id="a-1",
        text="Piotr przygotuje migrację schematu do czwartku.",
        owner="Piotr",
        task="Przygotować migrację schematu",
        deadline="czwartek",
        utterance_codes=["U001"],
        source_spans=[span],
        global_importance=0.85,
        role_relevance=0.92,
        inclusion_reason="both",
        verification_status="supported",
    )
    assert isinstance(action, BulletItem)
    assert action.fact_type == "action_item"

    decision_bullet = BulletItem(
        id="d-1",
        text="Wdrożenie API v2 w piątek.",
        fact_type="decision",
        utterance_codes=["U001"],
        source_spans=[span],
        global_importance=0.9,
        role_relevance=0.8,
        inclusion_reason="global_quota",
        verification_status="supported",
    )
    doc = MinutesDocument(
        meeting_title="Sprint Planning",
        role_name="Software Developer",
        output_language="pl",
        executive_summary="Zespół zatwierdził termin wdrożenia API v2.",
        for_you=[decision_bullet],
        decisions=[decision_bullet],
        action_items=[action],
        risks_and_questions=[],
        other_topics=[],
    )
    assert MinutesDocument.model_validate_json(doc.model_dump_json()) == doc

    ev = ProgressEvent(
        stage="map",
        message="Przetwarzanie chunka 2/4",
        current=2,
        total=4,
        percent=50.0,
        status="running",
    )
    assert ev.percent == 50.0

    cfg = PipelineConfig()
    assert cfg.model_profile == "fast_4gb"
    assert cfg.mode == "pipeline"
    assert cfg.enable_deep_scan is False
    assert cfg.enable_llm_scoring is True
    assert cfg.enable_llm_verification is True
    assert cfg.fast_synthesis is True
    assert cfg.selective_llm_verification is True

    req = GenerateMinutesRequest(role_profile_id="preset-pm")
    assert req.fast_synthesis is True
    assert req.selective_llm_verification is True


# ---------------------------------------------------------------------------
# 3. SQLite database, preset seeding, caching, and repositories tests
# ---------------------------------------------------------------------------


@pytest.fixture()
def initialized_db(tmp_path: Path) -> Database:
    db = Database(tmp_path / "test_summary.db")
    db.init_db(seed_presets=True)
    return db


def _sample_parsed_transcript() -> ParsedTranscript:
    canonical = (
        "[U001] [00:00:05] Anna: Zatwierdzamy roadmapę na Q3.\n"
        "[U002] [00:00:18] Marek: Przygotuję projekt API do piątku."
    )
    line1, line2 = canonical.splitlines()
    return ParsedTranscript(
        source_format="vtt",
        detected_language="pl",
        canonical_text=canonical,
        utterances=[
            Utterance(
                utterance_code="U001",
                seq_index=0,
                speaker="Anna",
                start_sec=5.0,
                end_sec=14.0,
                start_char=0,
                end_char=len(line1),
                text="Zatwierdzamy roadmapę na Q3.",
            ),
            Utterance(
                utterance_code="U002",
                seq_index=1,
                speaker="Marek",
                start_sec=18.0,
                end_sec=26.0,
                start_char=len(line1) + 1,
                end_char=len(canonical),
                text="Przygotuję projekt API do piątku.",
            ),
        ],
    )


def test_preset_seeding_crud_reset_and_role_hash(initialized_db: Database) -> None:
    repo = RoleRepository(initialized_db)
    roles = repo.list_roles()
    assert len(roles) == 5
    assert {r.id for r in roles} == PRESET_ROLE_IDS == {
        "preset-pm",
        "preset-dev",
        "preset-em",
        "preset-sales",
        "preset-exec",
    }
    assert all(r.is_preset for r in roles)

    pm = repo.get_role("preset-pm")
    assert pm is not None and pm.name == "Product Manager"

    # Deterministic role_hash invariant to topic order / casing
    reordered_pm = pm.model_copy(
        update={"focus_topics": list(reversed([t.upper() for t in pm.focus_topics]))}
    )
    assert compute_role_hash(pm) == compute_role_hash(reordered_pm)
    dev = repo.get_role("preset-dev")
    assert dev is not None
    assert compute_role_hash(pm) != compute_role_hash(dev)

    # Create custom role
    custom = repo.create_role(
        RoleProfileCreate(
            name="Security Architect",
            focus_topics=["bezpieczeństwo", "OWASP", "audyt"],
            deprioritize=["marketing"],
            always_include=["decision", "risk"],
            detail_level="high",
            max_bullets=15,
        )
    )
    assert not custom.is_preset
    assert repo.get_role(custom.id) is not None

    # Edit preset then reset presets — preset restored, custom role preserved
    updated_pm = repo.update_role(
        "preset-pm",
        RoleProfileUpdate(name="Modified PM", max_bullets=20),
    )
    assert updated_pm is not None
    assert updated_pm.name == "Modified PM"
    assert updated_pm.max_bullets == 20

    after_reset = repo.reset_presets()
    by_id = {r.id: r for r in after_reset}
    assert by_id["preset-pm"].name == "Product Manager"
    assert by_id["preset-pm"].max_bullets == 14
    assert custom.id in by_id

    # Delete custom role
    assert repo.delete_role(custom.id) is True
    assert repo.get_role(custom.id) is None
    assert len(PRESET_ROLES) == 5


def test_glossary_crud(initialized_db: Database) -> None:
    repo = GlossaryRepository(initialized_db)
    term = repo.create_term(
        GlossaryTermCreate(
            term="SLA",
            expansion="Service Level Agreement",
            category="biznes",
            notes="Umowa o poziomie usług",
        )
    )
    assert repo.get_term(term.id) == term
    assert len(repo.list_terms()) == 1

    updated = repo.update_term(term.id, GlossaryTermUpdate(category="kontrakty"))
    assert updated is not None and updated.category == "kontrakty"
    assert repo.delete_term(term.id) is True
    assert repo.list_terms() == []


def test_meeting_cache_embeddings_and_runs_crud(initialized_db: Database) -> None:
    mtg_repo = MeetingRepository(initialized_db)
    run_repo = MinutesRunRepository(initialized_db)
    role_repo = RoleRepository(initialized_db)

    meeting = mtg_repo.create_meeting(
        title="Q3 Planning",
        parsed=_sample_parsed_transcript(),
        source_filename="planning.vtt",
        adhoc_glossary=[GlossaryTermCreate(term="Q3", expansion="Trzeci kwartał")],
    )
    assert isinstance(meeting, MeetingDetail)
    assert len(meeting.utterances) == 2
    assert meeting.adhoc_glossary[0].term == "Q3"
    assert mtg_repo.has_base_cache(meeting.id) is False

    # Embedding roundtrip
    vec_in = np.array([0.25, -0.5, 0.75, 0.125], dtype=np.float32)
    blob = encode_embedding(vec_in)
    assert blob is not None
    vec_out = decode_embedding(blob)
    assert vec_out is not None
    assert np.allclose(vec_in, vec_out)

    # Save chunks + embeddings
    chunks = [
        Chunk(
            chunk_index=0,
            utterance_codes=["U001", "U002"],
            text=meeting.canonical_text,
            token_estimate=42,
        )
    ]
    mtg_repo.save_chunks(meeting.id, chunks, embeddings=[vec_in])
    cached_chunks = mtg_repo.get_chunks(meeting.id)
    assert len(cached_chunks) == 1
    assert cached_chunks[0][0].utterance_codes == ["U001", "U002"]
    assert cached_chunks[0][1] is not None
    assert np.allclose(cached_chunks[0][1], vec_in)

    # Save base facts + deep scan facts
    base_fact = ExtractedFact(
        id="fact-base-1",
        scope="base",
        fact_type="decision",
        content="Zatwierdzono roadmapę Q3.",
        utterance_codes=["U001"],
        quote="Zatwierdzamy roadmapę na Q3.",
        base_global_importance=0.9,
    )
    mtg_repo.save_extracted_facts(
        meeting.id,
        [base_fact],
        scope="base",
        embeddings=[vec_in],
        extraction_model="qwen3:4b",
    )
    assert mtg_repo.has_base_cache(meeting.id) is True
    loaded_base = mtg_repo.get_extracted_facts(meeting.id, scope="base")
    assert len(loaded_base) == 1
    assert loaded_base[0][0].content == base_fact.content
    assert loaded_base[0][1] is not None
    assert np.allclose(loaded_base[0][1], vec_in)

    dev_role = role_repo.get_role("preset-dev")
    assert dev_role is not None
    role_hash = compute_role_hash(dev_role)
    assert mtg_repo.has_role_deep_scan(meeting.id, role_hash) is False

    deep_fact = ExtractedFact(
        id="fact-deep-1",
        scope="role_deep_scan",
        role_hash=role_hash,
        fact_type="action_item",
        content="Marek przygotuje projekt API do piątku.",
        owner="Marek",
        deadline="piątek",
        utterance_codes=["U002"],
        base_global_importance=0.8,
    )
    mtg_repo.save_extracted_facts(
        meeting.id,
        [deep_fact],
        scope="role_deep_scan",
        role_hash=role_hash,
        embeddings=[vec_in],
    )
    mtg_repo.record_role_deep_scan(
        meeting_id=meeting.id,
        role_profile_id=dev_role.id,
        role_hash=role_hash,
        model_name="qwen3:4b",
        extra_facts_count=1,
    )
    assert mtg_repo.has_role_deep_scan(meeting.id, role_hash) is True
    loaded_deep = mtg_repo.get_extracted_facts(
        meeting.id, scope="role_deep_scan", role_hash=role_hash
    )
    assert len(loaded_deep) == 1
    assert loaded_deep[0][0].scope == "role_deep_scan"
    assert loaded_deep[0][0].role_hash == role_hash

    # Create MinutesRun, edit it, compare two runs, reset edits
    generated_doc = MinutesDocument(
        meeting_title="Q3 Planning",
        role_name="Software Developer",
        output_language="pl",
        executive_summary="Zatwierdzono roadmapę Q3 i zadania API.",
        decisions=[
            BulletItem(
                id="b-1",
                text="Zatwierdzono roadmapę Q3.",
                fact_type="decision",
                utterance_codes=["U001"],
            )
        ],
    )
    run_a = run_repo.create_run(
        meeting_id=meeting.id,
        role_profile_id="preset-dev",
        role_name="Software Developer",
        config=PipelineConfig(),
        generated_minutes=generated_doc,
        metrics={"elapsed_sec": 1.2, "llm_calls": 3},
    )
    assert run_a.edited_minutes is None
    assert run_a.metrics["llm_calls"] == 3

    edited_doc = generated_doc.model_copy(update={"executive_summary": "Wersja po edycji ręcznej."})
    updated_run = run_repo.save_edited_minutes(run_a.id, edited_doc)
    assert updated_run is not None
    assert updated_run.edited_minutes is not None
    assert updated_run.edited_minutes.executive_summary == "Wersja po edycji ręcznej."

    summaries = mtg_repo.list_meetings()
    assert len(summaries) == 1
    assert summaries[0].utterance_count == 2
    assert summaries[0].run_count == 1

    comparison = RoleComparisonResponse(
        run_a=updated_run,
        run_b=updated_run,
        shared_utterance_codes=["U001"],
    )
    assert comparison.shared_utterance_codes == ["U001"]

    cleared = run_repo.clear_edited_minutes(run_a.id)
    assert cleared is not None and cleared.edited_minutes is None

    # Clear cache & verify cascade delete on meeting deletion
    mtg_repo.clear_extraction_cache(meeting.id)
    assert mtg_repo.has_base_cache(meeting.id) is False
    assert mtg_repo.get_chunks(meeting.id) == []
    assert mtg_repo.get_extracted_facts(meeting.id, scope="base") == []

    assert mtg_repo.delete_meeting(meeting.id) is True
    assert mtg_repo.get_meeting(meeting.id) is None
    assert run_repo.get_run(run_a.id) is None


# ---------------------------------------------------------------------------
# 4. LLMClient, MockLLMClient, and OllamaClient tests
# ---------------------------------------------------------------------------


class _SimpleFactList(BaseModel):
    summary: str
    utterance_codes: list[str]
    score: float = Field(ge=0.0, le=1.0)


def test_thinking_tag_stripping_and_json_extraction() -> None:
    raw = (
        "<think>\nLet me analyze the transcript carefully.\n</think>\n"
        '```json\n{"summary": "OK", "utterance_codes": ["U001"], "score": 0.9}\n```'
    )
    assert strip_thinking_tags("<think>secret</think>Hello world") == "Hello world"
    assert strip_thinking_tags("Visible<think>unclosed reasoning") == "Visible"
    extracted = extract_json_payload(raw)
    assert json.loads(extracted)["summary"] == "OK"


@pytest.mark.asyncio
async def test_mock_llm_client_deterministic_and_unit_norm() -> None:
    client = MockLLMClient()
    assert isinstance(client, LLMClient)
    assert await client.health_check() is True
    models = await client.list_models()
    assert "qwen3:4b" in models
    assert "bge-m3" in models

    # Deterministic embeddings with unit norm & lexical similarity property
    texts = [
        "Wdrożenie nowego API mikroserwisów i architektura backendu",
        "Nowe API mikroserwisów i architektura backendu wdrożenie",
        "Budżet marketingowy kampanii na targi branżowe w Krakowie",
    ]
    embs_1 = await client.embed_batch(texts)
    embs_2 = await client.embed_batch(texts)
    assert embs_1 == embs_2
    assert len(embs_1) == 3

    arr = [np.array(e, dtype=np.float64) for e in embs_1]
    for v in arr:
        assert np.isclose(np.linalg.norm(v), 1.0, atol=1e-6)

    sim_near_dup = float(np.dot(arr[0], arr[1]))
    sim_unrelated = float(np.dot(arr[0], arr[2]))
    assert sim_near_dup > 0.85
    assert sim_near_dup > sim_unrelated + 0.5
    assert deterministic_hash_embedding("") is not None

    # Schema-valid chat_json for arbitrary model & MinutesDocument
    parsed_simple = await client.chat_json(
        [{"role": "user", "content": "[U007] Anna: Ustalono termin wdrożenia."}],
        _SimpleFactList,
    )
    assert parsed_simple.utterance_codes == ["U007"]
    assert 0.0 <= parsed_simple.score <= 1.0

    minutes = await client.chat_json(
        [{"role": "user", "content": "[U003] Jan: Zamykamy sprint."}],
        MinutesDocument,
    )
    assert isinstance(minutes, MinutesDocument)
    assert minutes.decisions[0].utterance_codes == ["U003"]

    text_out = await client.chat_text([{"role": "user", "content": "[U009] Test"}])
    assert "U009" in text_out
    assert client.chat_json_calls == 2
    assert client.chat_text_calls == 1
    assert client.embed_calls == 2


@pytest.mark.asyncio
async def test_ollama_client_think_stripping_json_retry_and_embed() -> None:
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        calls.append({"path": request.url.path, "body": body})

        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen3:4b"}, {"name": "bge-m3"}]},
            )

        if request.url.path == "/api/embed":
            inputs = body["input"]
            return httpx.Response(
                200,
                json={"embeddings": [[0.6, 0.8] for _ in inputs]},
            )

        if request.url.path == "/api/chat":
            chat_call_idx = sum(1 for c in calls if c["path"] == "/api/chat")
            if chat_call_idx == 1:
                # Simulate malformed JSON / schema violation with leaked <think> tag
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": '<think>hmm</think>{"summary": "bad", "score": 9.9}',
                        }
                    },
                )
            if chat_call_idx == 2:
                # Repair retry succeeds with <think> block around valid JSON
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<think>fixed schema</think>\n"
                                '{"summary": "Repaired", '
                                '"utterance_codes": ["U001"], "score": 0.85}'
                            ),
                        }
                    },
                )
            # Plain chat_text call
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": "<think>internal thought</think>Final clean answer.",
                    }
                },
            )

        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = OllamaClient(
            base_url="http://127.0.0.1:11434",
            default_model="qwen3:4b",
            http_client=http_client,
        )
        assert isinstance(client, LLMClient)
        assert await client.health_check() is True
        assert await client.list_models() == ["bge-m3", "qwen3:4b"]

        result = await client.chat_json(
            [{"role": "user", "content": "Extract fact from [U001]."}],
            _SimpleFactList,
            temperature=0.1,
            num_ctx=4096,
        )
        assert result.summary == "Repaired"
        assert result.utterance_codes == ["U001"]
        assert result.score == 0.85

        # Verify Qwen3 sent think=False, stream=True, num_predict, and repair temperature=0.0
        chat_calls = [c["body"] for c in calls if c["path"] == "/api/chat"]
        assert len(chat_calls) == 2
        assert chat_calls[0]["stream"] is True
        assert chat_calls[0]["think"] is False
        assert chat_calls[0]["options"]["num_ctx"] == 4096
        assert chat_calls[0]["options"]["num_predict"] == 2048
        assert chat_calls[1]["options"]["temperature"] == 0.0

        text = await client.chat_text([{"role": "user", "content": "Say hi"}])
        assert text == "Final clean answer."

        embs = await client.embed_batch(["hello", "world"])
        assert embs == [[0.6, 0.8], [0.6, 0.8]]
        assert await client.embed_batch([]) == []


@pytest.mark.asyncio
async def test_ollama_client_streaming_ndjson_think_fallback_and_read_timeout() -> None:
    calls: list[dict] = []

    def streaming_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        calls.append({"path": request.url.path, "body": body})

        # First call simulates older Ollama build rejecting `think` with HTTP 400
        if len(calls) == 1 and "think" in body:
            return httpx.Response(400, json={"error": "unknown field think"})

        ndjson = "\n".join(
            [
                json.dumps(
                    {"message": {"role": "assistant", "content": '{"summary": '}, "done": False}
                ),
                json.dumps(
                    {
                        "message": {"role": "assistant", "content": '"Streamed OK", '},
                        "done": False,
                    }
                ),
                json.dumps(
                    {
                        "message": {
                            "role": "assistant",
                            "content": '"utterance_codes": ["U002"], "score": 0.9}',
                        },
                        "done": False,
                    }
                ),
                json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}),
            ]
        )
        return httpx.Response(200, content=ndjson.encode("utf-8"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(streaming_handler)) as http_client:
        client = OllamaClient(
            base_url="http://127.0.0.1:11434",
            default_model="qwen3:4b",
            default_num_predict=1536,
            http_client=http_client,
        )
        parsed = await client.chat_json(
            [{"role": "user", "content": "Extract [U002]"}],
            _SimpleFactList,
        )
        assert parsed.summary == "Streamed OK"
        assert parsed.utterance_codes == ["U002"]
        assert parsed.score == 0.9
        assert len(calls) == 2
        assert calls[0]["body"]["stream"] is True
        assert calls[0]["body"]["options"]["num_predict"] == 1536
        assert "think" in calls[0]["body"]
        assert "think" not in calls[1]["body"]

    # Empty ReadTimeout("") must include exception class name (never blank after colon)
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("")

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as http_client:
        client = OllamaClient(http_client=http_client)
        with pytest.raises(LLMConnectionError, match="ReadTimeout"):
            await client.chat_text([{"role": "user", "content": "hi"}])
        with pytest.raises(LLMConnectionError, match="ReadTimeout"):
            await client.embed_batch(["hi"])
        with pytest.raises(LLMConnectionError, match="ReadTimeout"):
            await client.list_models()

    # Repair retry truncates huge broken responses so 4K num_ctx is never overflowed
    repair_bodies: list[dict] = []

    def truncated_then_ok(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        repair_bodies.append(body)
        if len(repair_bodies) == 1:
            huge_broken = '{"summary": "' + ("x" * 5000)
            return httpx.Response(
                200, json={"message": {"role": "assistant", "content": huge_broken}}
            )
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": '{"summary": "Compact", "utterance_codes": ["U001"], "score": 0.8}',
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(truncated_then_ok)) as http_client:
        client = OllamaClient(http_client=http_client)
        repaired = await client.chat_json([{"role": "user", "content": "test"}], _SimpleFactList)
        assert repaired.summary == "Compact"
        assert len(repair_bodies) == 2
        assistant_msg = repair_bodies[1]["messages"][-2]["content"]
        assert len(assistant_msg) < 1500
        assert "truncated" in assistant_msg


@pytest.mark.asyncio
async def test_ollama_client_raises_validation_and_connection_errors() -> None:
    def always_bad_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "not json"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(always_bad_json)) as http_client:
        client = OllamaClient(http_client=http_client)
        with pytest.raises(LLMValidationError):
            await client.chat_json([{"role": "user", "content": "test"}], _SimpleFactList)

    def connection_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    async with httpx.AsyncClient(transport=httpx.MockTransport(connection_error)) as http_client:
        client = OllamaClient(http_client=http_client)
        assert await client.health_check() is False
        with pytest.raises(LLMConnectionError):
            await client.list_models()

    # Ensure datetime sanity
    assert datetime.now(UTC).tzinfo is not None


@pytest.mark.asyncio
async def test_ollama_client_num_gpu_keep_alive_num_predict_and_counters() -> None:
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        calls.append({"path": request.url.path, "body": body})
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0] for _ in body["input"]]})
        if request.url.path == "/api/chat":
            if body.get("format") is not None:
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": (
                                '{"summary": "OK", "utterance_codes": ["U001"], "score": 0.9}'
                            ),
                        }
                    },
                )
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "Short executive summary."}},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = OllamaClient(
            base_url="http://127.0.0.1:11434",
            default_model="qwen3:4b",
            default_num_gpu=99,
            embed_num_gpu=0,
            chat_keep_alive="15m",
            embed_keep_alive="10m",
            http_client=http_client,
        )
        assert (client.chat_json_calls, client.chat_text_calls, client.embed_calls) == (0, 0, 0)

        # chat_json inherits default_num_gpu=99 and chat_keep_alive="15m"
        await client.chat_json(
            [{"role": "user", "content": "[U001] Test"}],
            _SimpleFactList,
            num_ctx=4096,
        )
        # chat_text with per-call num_predict=220 and num_gpu override=0
        out = await client.chat_text(
            [{"role": "user", "content": "Summarize briefly"}],
            num_ctx=4096,
            num_gpu=0,
            num_predict=220,
        )
        assert out == "Short executive summary."

        # embed_batch pins bge-m3 to CPU (num_gpu=0) with embed_keep_alive="10m"
        embs = await client.embed_batch(["fakt pierwszy", "fakt drugi"])
        assert len(embs) == 2
        assert await client.embed_batch([]) == []

        assert client.chat_json_calls == 1
        assert client.chat_text_calls == 1
        assert client.embed_calls == 1

    chat_reqs = [c["body"] for c in calls if c["path"] == "/api/chat"]
    embed_reqs = [c["body"] for c in calls if c["path"] == "/api/embed"]
    assert len(chat_reqs) == 2
    assert len(embed_reqs) == 1

    assert chat_reqs[0]["keep_alive"] == "15m"
    assert chat_reqs[0]["options"]["num_gpu"] == 99
    assert chat_reqs[0]["options"]["num_predict"] == 2048

    assert chat_reqs[1]["keep_alive"] == "15m"
    assert chat_reqs[1]["options"]["num_gpu"] == 0
    assert chat_reqs[1]["options"]["num_predict"] == 220

    assert embed_reqs[0]["keep_alive"] == "10m"
    assert embed_reqs[0]["options"] == {"num_gpu": 0}
