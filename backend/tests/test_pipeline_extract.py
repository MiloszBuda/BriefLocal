"""Unit tests for baseline, chunker, extractor, reducer, and Role Deep Scan modules."""

from __future__ import annotations

import numpy as np
import pytest

from backend.app.db.seed import PRESET_ROLES, compute_role_hash
from backend.app.llm.mock_client import MockLLMClient
from backend.app.models.schemas import (
    Chunk,
    ExtractedFact,
    GlossaryTerm,
    MinutesDocument,
    PipelineConfig,
    Utterance,
)
from backend.app.pipeline.baseline import resolve_output_language, run_baseline_minutes
from backend.app.pipeline.chunker import (
    chunk_utterances,
    effective_chunk_target_tokens,
    estimate_tokens,
    format_utterance_line,
)
from backend.app.pipeline.deep_scan import run_role_deep_scan
from backend.app.pipeline.extractor import (
    ChunkExtractionResponse,
    RawExtractedFact,
    _clean_first_person_phrasing,
    _clear_conflicting_decision_deadline,
    _has_ungrounded_metric_number,
    _normalize_optional_str,
    _sanitize_invented_years,
    _strip_decision_prefix,
    build_deterministic_quote,
    extract_action_owner_and_deadline,
    extract_chunk_facts,
    extract_meeting_facts,
)
from backend.app.pipeline.reducer import (
    MergedFactResponse,
    _owners_match,
    has_numeric_conflict,
    lexical_jaccard,
    reduce_and_deduplicate_facts,
)


def _make_utterances(
    count: int,
    text_prefix: str = "Rozmawiamy o planie wdrożenia API",
) -> list[Utterance]:
    utterances: list[Utterance] = []
    offset = 0
    speakers = ["Anna", "Marek", "Kasia"]
    for idx in range(count):
        code = f"U{idx + 1:03d}"
        text = f"{text_prefix} w module numer {idx + 1} oraz ustalamy szczegóły techniczne."
        utterances.append(
            Utterance(
                utterance_code=code,
                seq_index=idx,
                speaker=speakers[idx % len(speakers)],
                start_sec=float(idx * 10),
                end_sec=float(idx * 10 + 8),
                start_char=offset,
                end_char=offset + len(text),
                text=text,
            )
        )
        offset += len(text) + 1
    return utterances


# ---------------------------------------------------------------------------
# 1. Chunker tests
# ---------------------------------------------------------------------------


def test_estimate_tokens_and_chunk_boundaries_overlap() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("   ") == 0
    assert estimate_tokens("Zatwierdzono wdrożenie API v2.") > 0

    assert chunk_utterances([]) == []
    with pytest.raises(ValueError):
        chunk_utterances(_make_utterances(2), target_tokens=0)
    with pytest.raises(ValueError):
        chunk_utterances(_make_utterances(2), target_tokens=100, overlap_utterances=-1)

    utts = _make_utterances(12)
    chunks = chunk_utterances(utts, target_tokens=90, overlap_utterances=2)
    assert len(chunks) >= 3

    # Verify every utterance appears intact (never split mid-utterance) and all codes are covered.
    covered = set()
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.token_estimate > 0
        for code in chunk.utterance_codes:
            assert f"[{code}]" in chunk.text
            covered.add(code)
    assert covered == {u.utterance_code for u in utts}

    # Verify overlap of consecutive chunks is 2 utterances (or <= len(prev) - 1).
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        expected_overlap = min(2, max(0, len(prev.utterance_codes) - 1))
        assert prev.utterance_codes[-expected_overlap:] == nxt.utterance_codes[:expected_overlap]


def test_chunker_handles_single_huge_utterance_gracefully() -> None:
    huge_text = " ".join(["architektura"] * 400)
    utts = [
        Utterance(
            utterance_code="U001",
            seq_index=0,
            speaker="Jan",
            start_char=0,
            end_char=len(huge_text),
            text=huge_text,
        ),
        Utterance(
            utterance_code="U002",
            seq_index=1,
            speaker="Ewa",
            start_char=len(huge_text) + 1,
            end_char=len(huge_text) + 20,
            text="Krótka odpowiedź.",
        ),
    ]
    chunks = chunk_utterances(utts, target_tokens=100, overlap_utterances=2)
    assert len(chunks) == 2
    assert chunks[0].utterance_codes == ["U001"]
    assert chunks[1].utterance_codes == ["U002"]


def test_effective_chunk_target_tokens_caps_for_4k_vram_profiles() -> None:
    assert effective_chunk_target_tokens(1800, 4096) == 1350
    assert effective_chunk_target_tokens(1800, 2048) == 1350
    assert effective_chunk_target_tokens(850, 4096) == 850
    assert effective_chunk_target_tokens(1800, 6144) == 1800
    with pytest.raises(ValueError):
        effective_chunk_target_tokens(0, 4096)


def test_polish_aware_estimate_tokens_and_no_timestamp_format_utterance_line() -> None:
    # Polish text with diacritics should yield higher BPE token count than same-length English
    pl_text = (
        "Zatwierdziliśmy wdrożenie płatności zbliżeniowych oraz rozszerzenie zespołu "
        "inżynierów bezpieczeństwa przed końcem kwartału."
    )
    en_text = (
        "We approved the launch of standard billing features and expansion of the core "
        "platform engineering team before the end of quarter."
    )
    assert estimate_tokens(pl_text) > estimate_tokens(en_text)

    # Digits and timestamps carry meaningful BPE token cost
    with_ts = "[U001] [00:12:34] Anna: Test 180 tys. PLN na 2025-10-15."
    without_ts = "[U001] Anna: Test 180 tys. PLN na 2025-10-15."
    assert estimate_tokens(with_ts) >= estimate_tokens(without_ts) + 5

    utt = Utterance(
        utterance_code="U004",
        seq_index=3,
        speaker="Marek",
        start_sec=75.0,
        end_sec=82.0,
        start_char=0,
        end_char=30,
        text="Wdrażamy PgBouncer w czwartek.",
    )
    default_line = format_utterance_line(utt)
    assert default_line == "[U004] Marek: Wdrażamy PgBouncer w czwartek."
    assert "[00:01:15]" not in default_line

    ts_line = format_utterance_line(utt, include_timestamp=True)
    assert ts_line == "[U004] [00:01:15] Marek: Wdrażamy PgBouncer w czwartek."

    # Default chunk_utterances omits [HH:MM:SS] to save prompt tokens
    chunks = chunk_utterances([utt], target_tokens=500)
    assert "[00:01:15]" not in chunks[0].text


# ---------------------------------------------------------------------------
# 2. Baseline tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_baseline_minutes_single_call_and_truncation() -> None:
    llm = MockLLMClient()
    pm_role = next(r for r in PRESET_ROLES if r.id == "preset-pm")
    glossary = [GlossaryTerm(id="g1", term="SLA", expansion="Service Level Agreement")]
    utts = _make_utterances(60, text_prefix="Długi opis ustaleń biznesowych i technicznych")

    captured_prompts: list[str] = []

    def handler(messages: list[dict[str, str]]) -> MinutesDocument:
        captured_prompts.append(messages[-1]["content"])
        return MinutesDocument(
            meeting_title="Ignored Title",
            role_name="Ignored Role",
            output_language="en",
            executive_summary="Podsumowanie spotkania baseline.",
            decisions=[],
            action_items=[],
        )

    llm.register_handler(MinutesDocument, handler)
    doc = await run_baseline_minutes(
        utterances=utts,
        meeting_title="Q3 Sync",
        role=pm_role,
        glossary=glossary,
        config=PipelineConfig(mode="baseline", output_language="auto", model_profile="fast_4gb"),
        llm=llm,
    )

    assert llm.chat_json_calls == 1
    assert doc.meeting_title == "Q3 Sync"
    assert doc.role_name == "Product Manager"
    assert doc.output_language == "pl"
    assert "SLA: Service Level Agreement" in captured_prompts[0]

    # Language detection check for English transcript
    en_utts = [
        Utterance(
            utterance_code="U001",
            seq_index=0,
            speaker="Alice",
            start_char=0,
            end_char=80,
            text="We will finalize the roadmap and review the meeting decisions with the team.",
        )
    ]
    assert resolve_output_language("auto", en_utts) == "en"
    assert resolve_output_language("pl", en_utts) == "pl"


# ---------------------------------------------------------------------------
# 3. Extractor tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extractor_filters_invalid_utterance_codes_and_reports_progress() -> None:
    llm = MockLLMClient()
    glossary = [GlossaryTerm(id="g1", term="K8s", expansion="Kubernetes")]
    chunks = [
        Chunk(
            chunk_index=0,
            utterance_codes=["U001", "U002"],
            text="[U001] Anna: Migracja na K8s w piątek.\n[U002] Marek: Przygotuję manifesty.",
            token_estimate=30,
        ),
        Chunk(
            chunk_index=1,
            utterance_codes=["U002", "U003"],
            text="[U002] Marek: Przygotuję manifesty.\n[U003] Ewa: Uwaga na limit VRAM.",
            token_estimate=30,
        ),
    ]

    prompts_seen: list[str] = []

    def extract_handler(messages: list[dict[str, str]]) -> ChunkExtractionResponse:
        prompt = messages[-1]["content"]
        prompts_seen.append(prompt)
        if "Chunk #0" in prompt:
            return ChunkExtractionResponse(
                facts=[
                    RawExtractedFact(
                        fact_type="decision",
                        content="Zatwierdzono migrację na Kubernetes w piątek.",
                        owner="N/A",
                        deadline="piątek",
                        utterance_codes=["[u001]", "U999"],  # U999 must be stripped!
                        base_global_importance=0.9,
                    ),
                    RawExtractedFact(
                        fact_type="risk",
                        content="Halucynowany fakt bez poprawnego kodu.",
                        utterance_codes=["U888"],  # Must be dropped entirely!
                        base_global_importance=0.8,
                    ),
                ]
            )
        return ChunkExtractionResponse(
            facts=[
                RawExtractedFact(
                    fact_type="risk",
                    content="Ryzyko przekroczenia limitu VRAM.",
                    utterance_codes=["U003"],
                    base_global_importance=0.8,
                )
            ]
        )

    llm.register_handler(ChunkExtractionResponse, extract_handler)

    progress_events: list[tuple[int, int]] = []

    async def on_progress(done: int, total: int) -> None:
        progress_events.append((done, total))

    facts = await extract_meeting_facts(
        chunks=chunks,
        glossary=glossary,
        llm=llm,
        model="qwen3:4b",
        num_ctx=4096,
        num_gpu=99,
        on_progress=on_progress,
    )

    assert len(facts) == 2
    assert facts[0].utterance_codes == ["U001"]
    assert facts[0].owner is None  # "N/A" normalized to None
    assert facts[0].quote == "Migracja na K8s w piątek."  # Deterministic backfill from U001
    assert facts[0].topic_tags == ["K8s"]  # Deterministic glossary match
    assert facts[0].scope == "base"
    assert facts[1].utterance_codes == ["U003"]
    assert facts[1].quote == "Uwaga na limit VRAM."
    assert facts[1].topic_tags == []
    assert progress_events == [(1, 2), (2, 2)]
    assert all("K8s = Kubernetes" in p for p in prompts_seen)
    # KV-prefix cache ordering: static Domain glossary must precede dynamic Chunk header!
    for prompt in prompts_seen:
        assert prompt.index("Domain glossary:") < prompt.index("Chunk #")
    # Verify num_gpu=99 forwarded cleanly to LLM client
    assert all(entry["num_gpu"] == 99 for entry in llm.call_log if entry["method"] == "chat_json")

    # Deterministic quote cleanly truncates very long utterances to <= 180 chars
    long_utt = "Słowo " * 50
    trunc_quote = build_deterministic_quote(["U001"], {"U001": ("Anna", long_utt)})
    assert len(trunc_quote) <= 180
    assert trunc_quote.endswith("…")

    # Empty chunk returns empty list without calling LLM
    empty_res = await extract_chunk_facts(
        Chunk(chunk_index=9, utterance_codes=[], text="", token_estimate=0),
        glossary=[],
        llm=llm,
        model="qwen3:4b",
    )
    assert empty_res == []


def test_extraction_json_schemas_require_all_properties() -> None:
    fact_schema = RawExtractedFact.model_json_schema()
    fact_props = set(fact_schema["properties"].keys())
    assert set(fact_schema["required"]) == fact_props
    assert fact_props == {
        "fact_type",
        "content",
        "utterance_codes",
        "owner",
        "deadline",
        "base_global_importance",
    }
    assert "quote" not in fact_props
    assert "topic_tags" not in fact_props

    resp_schema = ChunkExtractionResponse.model_json_schema()
    assert set(resp_schema["required"]) == set(resp_schema["properties"].keys())
    nested_fact = resp_schema["$defs"]["RawExtractedFact"]
    assert set(nested_fact["required"]) == set(nested_fact["properties"].keys())
    assert {"owner", "deadline"}.issubset(set(nested_fact["required"]))


@pytest.mark.asyncio
async def test_action_item_owner_deadline_fallback_and_terse_fragment_expansion() -> None:
    # Direct helper checks (Polish & English)
    owner, deadline = extract_action_owner_and_deadline(
        "Kasia (Sales) wyśle do FinPay zaktualizowany harmonogram rolloutu do jutra do 12:00"
    )
    assert owner == "Kasia (Sales)"
    assert deadline == "do jutra do 12:00"

    en_owner, en_deadline = extract_action_owner_and_deadline(
        "Alice will send the rollout plan by Friday at 5pm"
    )
    assert en_owner == "Alice"
    assert en_deadline == "by Friday at 5pm"

    # End-to-end chunk extraction fallback when a 4B model omits owner/deadline or emits bare metric
    chunk = Chunk(
        chunk_index=0,
        utterance_codes=["U002", "U005", "U008", "U009"],
        text=(
            "[U002] [00:00:35] Marek (Tech Lead): Podczas testów obciążeniowych wykryliśmy "
            "wzrost opóźnień bazy PostgreSQL przy 800 req/s.\n"
            "[U005] [00:02:05] Kasia (Sales): Jeśli dowieziemy BLIK 15 października, podpiszą "
            "aneks na 180 tys. PLN rocznie.\n"
            "[U008] [00:03:25] Piotr (EM): To wciąż otwarte pytanie — Tomek bierze urlop, "
            "muszę do poniedziałku ustalić zastępstwo w zespole SRE.\n"
            "[U009] [00:03:54] Kasia (Sales): Wyślę do FinPay zaktualizowany harmonogram "
            "rolloutu do jutra do 12:00."
        ),
        token_estimate=95,
    )

    llm = MockLLMClient()
    llm.register_handler(
        ChunkExtractionResponse,
        lambda _msgs: ChunkExtractionResponse(
            facts=[
                RawExtractedFact(
                    fact_type="action_item",
                    content=(
                        "Wysłać do FinPay zaktualizowany harmonogram rolloutu do jutra do 12:00."
                    ),
                    owner=None,
                    deadline=None,
                    utterance_codes=["U009"],
                    base_global_importance=0.85,
                ),
                RawExtractedFact(
                    fact_type="action_item",
                    content="Ustalić zastępstwo w zespole SRE.",
                    owner=None,
                    deadline=None,
                    utterance_codes=["U008"],
                    base_global_importance=0.80,
                ),
                RawExtractedFact(
                    fact_type="metric",
                    content="800 req/s",
                    owner=None,
                    deadline=None,
                    utterance_codes=["U002"],
                    base_global_importance=0.65,
                ),
                RawExtractedFact(
                    fact_type="metric",
                    content="180 tys. PLN rocznie",
                    owner=None,
                    deadline=None,
                    utterance_codes=["U005"],
                    base_global_importance=0.70,
                ),
            ]
        ),
    )

    facts = await extract_chunk_facts(chunk, glossary=[], llm=llm, model="qwen3:4b")
    assert len(facts) == 4

    finpay_act = next(f for f in facts if f.utterance_codes == ["U009"])
    assert finpay_act.owner == "Kasia (Sales)"
    assert finpay_act.deadline == "do jutra do 12:00"

    sre_act = next(f for f in facts if f.utterance_codes == ["U008"])
    assert sre_act.owner == "Piotr (EM)"
    assert sre_act.deadline == "do poniedziałku"

    metric_fact = next(f for f in facts if f.utterance_codes == ["U002"])
    assert "PostgreSQL" in metric_fact.content
    assert "800 req/s" in metric_fact.content

    currency_fact = next(f for f in facts if f.utterance_codes == ["U005"])
    assert "aneks" in currency_fact.content
    assert "180 tys. PLN rocznie" in currency_fact.content


# ---------------------------------------------------------------------------
# 4. Reducer tests (embeddings=True and embeddings=False)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reducer_auto_merge_llm_merge_and_single_embed_batch() -> None:
    llm = MockLLMClient()

    # Exact near-duplicates (auto-merge >= 0.93) + distinct risk
    f1 = ExtractedFact(
        id="f1",
        fact_type="decision",
        content="Zatwierdzono wdrożenie API v2 na piątek",
        topic_tags=["API"],
        utterance_codes=["U001"],
        quote="Wdrożenie API v2 na piątek",
        base_global_importance=0.82,
    )
    f2 = ExtractedFact(
        id="f2",
        fact_type="decision",
        content="Zatwierdzono wdrożenie API v2 na piątek.",
        topic_tags=["release", "api"],
        utterance_codes=["U005"],
        quote="Potwierdzamy piątek",
        base_global_importance=0.91,
    )
    f3 = ExtractedFact(
        id="f3",
        fact_type="risk",
        content="Brak budżetu na zewnętrzny audyt bezpieczeństwa w Q4.",
        topic_tags=["budżet"],
        utterance_codes=["U010"],
        base_global_importance=0.77,
    )

    reduced, emb_map = await reduce_and_deduplicate_facts(
        facts=[f1, f2, f3],
        llm=llm,
        embed_model="bge-m3",
        chat_model="qwen3:4b",
        enable_embeddings=True,
        sim_threshold=0.84,
        auto_merge_threshold=0.93,
    )

    assert llm.embed_calls == 1  # Single batched embed phase!
    assert llm.chat_json_calls == 0  # Auto-merged deterministically without LLM!
    assert len(reduced) == 2

    decision = next(f for f in reduced if f.fact_type == "decision")
    assert decision.utterance_codes == ["U001", "U005"]
    assert decision.base_global_importance == pytest.approx(0.91)
    assert set(t.lower() for t in decision.topic_tags) == {"api", "release"}

    assert set(emb_map.keys()) == {f.id for f in reduced}
    for vec in emb_map.values():
        assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)


@pytest.mark.asyncio
async def test_reducer_deterministic_default_and_opt_in_llm_merge() -> None:
    class _FixedEmbedMock(MockLLMClient):
        async def embed_batch(self, texts: list[str], *, model: str | None = None):
            self.embed_calls += 1
            # cos([1, 0], [0.88, sqrt(1-0.88^2)]) = 0.88 -> in [0.84, 0.93)
            return [
                [1.0, 0.0],
                [0.88, float(np.sqrt(1.0 - 0.88**2))],
            ]

    f1 = ExtractedFact(
        id="f1",
        fact_type="decision",
        content="Przechodzimy na PostgreSQL 16.",
        utterance_codes=["U002"],
        base_global_importance=0.80,
    )
    f2 = ExtractedFact(
        id="f2",
        fact_type="decision",
        content="Zespół zaakceptował migrację bazy do PG16.",
        utterance_codes=["U009"],
        base_global_importance=0.88,
    )

    # Default use_llm_merge=False merges deterministically without LLM calls!
    llm_det = _FixedEmbedMock()
    reduced_det, emb_det = await reduce_and_deduplicate_facts(
        facts=[f1, f2],
        llm=llm_det,
        embed_model="bge-m3",
        chat_model="qwen3:4b",
        enable_embeddings=True,
        sim_threshold=0.84,
        auto_merge_threshold=0.93,
    )
    assert llm_det.embed_calls == 1
    assert llm_det.chat_json_calls == 0
    assert len(reduced_det) == 1
    assert reduced_det[0].utterance_codes == ["U002", "U009"]
    assert reduced_det[0].base_global_importance == pytest.approx(0.88)
    assert reduced_det[0].id in emb_det

    # Opt-in use_llm_merge=True calls LLM and forwards num_ctx and num_gpu
    llm = _FixedEmbedMock()
    llm.register_handler(
        MergedFactResponse,
        lambda _msgs: MergedFactResponse(
            content="Scalona decyzja o migracji bazy danych do PostgreSQL 16.",
            topic_tags=["database"],
            quote="Przechodzimy na PostgreSQL 16.",
        ),
    )

    reduced, emb_map = await reduce_and_deduplicate_facts(
        facts=[f1, f2],
        llm=llm,
        embed_model="bge-m3",
        chat_model="qwen3:4b",
        enable_embeddings=True,
        sim_threshold=0.84,
        auto_merge_threshold=0.93,
        use_llm_merge=True,
        num_ctx=6144,
        num_gpu=99,
    )

    assert llm.embed_calls == 1
    assert llm.chat_json_calls == 1
    assert len(reduced) == 1
    assert reduced[0].content == "Scalona decyzja o migracji bazy danych do PostgreSQL 16."
    assert reduced[0].utterance_codes == ["U002", "U009"]
    assert reduced[0].base_global_importance == pytest.approx(0.88)
    assert reduced[0].id in emb_map
    chat_entry = next(e for e in llm.call_log if e["method"] == "chat_json")
    assert chat_entry["num_ctx"] == 6144
    assert chat_entry["num_gpu"] == 99


@pytest.mark.asyncio
async def test_reducer_numeric_conflict_guard_prevents_false_merges() -> None:
    class _HighSimMock(MockLLMClient):
        async def embed_batch(self, texts: list[str], *, model: str | None = None):
            self.embed_calls += 1
            # Identical vectors (cosine = 1.0) to stress-test the numeric conflict guard!
            return [[1.0, 0.0] for _ in texts]

    sla_target = ExtractedFact(
        id="m1",
        fact_type="metric",
        content="Docelowe SLA platformy wynosi 99.95%.",
        utterance_codes=["U001"],
        base_global_importance=0.85,
    )
    sla_actual = ExtractedFact(
        id="m2",
        fact_type="metric",
        content="Rzeczywiste SLA platformy wyniosło 99.91%.",
        utterance_codes=["U002"],
        base_global_importance=0.85,
    )
    budget_a = ExtractedFact(
        id="m3",
        fact_type="metric",
        content="Aneks na 180 tys. PLN rocznie.",
        utterance_codes=["U003"],
        base_global_importance=0.80,
    )
    budget_b = ExtractedFact(
        id="m4",
        fact_type="metric",
        content="Budżet projektu wynosi 320 tys. PLN rocznie.",
        utterance_codes=["U004"],
        base_global_importance=0.80,
    )
    # Polish comma vs dot decimal should NOT falsely conflict
    sla_comma = ExtractedFact(
        id="m5",
        fact_type="metric",
        content="Docelowe SLA wynosi 99,95%.",
        utterance_codes=["U005"],
        base_global_importance=0.82,
    )

    assert has_numeric_conflict(sla_target, sla_actual) is True
    assert has_numeric_conflict(budget_a, budget_b) is True
    assert has_numeric_conflict(sla_target, sla_comma) is False

    llm = _HighSimMock()
    reduced, _ = await reduce_and_deduplicate_facts(
        facts=[sla_target, sla_actual, budget_a, budget_b, sla_comma],
        llm=llm,
        embed_model="bge-m3",
        chat_model="qwen3:4b",
        enable_embeddings=True,
        sim_threshold=0.84,
        auto_merge_threshold=0.93,
    )

    # sla_target + sla_comma merge cleanly, while conflicting figures remain separate!
    assert len(reduced) == 4
    merged_sla = next(f for f in reduced if "99.95%" in f.content)
    assert merged_sla.utterance_codes == ["U001", "U005"]
    assert any("99.91%" in f.content for f in reduced)
    assert any("180 tys." in f.content for f in reduced)
    assert any("320 tys." in f.content for f in reduced)


@pytest.mark.asyncio
async def test_reducer_lexical_fallback_when_embeddings_disabled() -> None:
    llm = MockLLMClient()
    assert lexical_jaccard("API migracja piątek", "API migracja piątek") == 1.0

    f1 = ExtractedFact(
        id="f1",
        fact_type="action_item",
        content="Marek przygotuje migrację API przed piątkiem",
        owner="Marek",
        utterance_codes=["U002"],
        base_global_importance=0.75,
    )
    f2 = ExtractedFact(
        id="f2",
        fact_type="action_item",
        content="Marek przygotuje migrację API przed piątkiem!",
        deadline="piątek",
        utterance_codes=["U006"],
        base_global_importance=0.85,
    )
    f3 = ExtractedFact(
        id="f3",
        fact_type="decision",
        content="Marek przygotuje migrację API przed piątkiem",  # Different fact_type -> NOT merged
        utterance_codes=["U007"],
        base_global_importance=0.90,
    )

    reduced, emb_map = await reduce_and_deduplicate_facts(
        facts=[f1, f2, f3],
        llm=llm,
        embed_model="bge-m3",
        chat_model="qwen3:4b",
        enable_embeddings=False,
        sim_threshold=0.84,
        auto_merge_threshold=0.93,
    )

    assert llm.embed_calls == 0
    assert emb_map == {}
    assert len(reduced) == 2
    action = next(f for f in reduced if f.fact_type == "action_item")
    assert action.utterance_codes == ["U002", "U006"]
    assert action.owner == "Marek"
    assert action.deadline == "piątek"


# ---------------------------------------------------------------------------
# 5. Role Deep Scan tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_role_deep_scan_selects_relevant_chunks_and_dedups_against_base() -> None:
    llm = MockLLMClient()
    dev_role = next(r for r in PRESET_ROLES if r.id == "preset-dev")
    expected_hash = compute_role_hash(dev_role)

    chunks = [
        Chunk(
            chunk_index=0,
            utterance_codes=["U001", "U002"],
            text="[U001] Anna: Omawiamy kampanię marketingową i budżet targowy.\n"
            "[U002] Piotr: Stoisko kosztuje 20 tysięcy.",
            token_estimate=25,
        ),
        Chunk(
            chunk_index=1,
            utterance_codes=["U003", "U004"],
            text="[U003] Marek: Architektura API ma dług techniczny i bugi w deploymentcie.\n"
            "[U004] Kasia: Wymagania techniczne wymagają refaktoru kolejki.",
            token_estimate=28,
        ),
    ]
    chunk_embs_list = await llm.embed_batch([c.text for c in chunks], model="bge-m3")
    chunk_embeddings = {c.chunk_index: emb for c, emb in zip(chunks, chunk_embs_list, strict=True)}

    base_facts = [
        ExtractedFact(
            id="base-1",
            scope="base",
            fact_type="decision",
            content="Zatwierdzono udział w targach branżowych.",
            utterance_codes=["U001"],
        )
    ]

    scanned_prompts: list[str] = []

    def deep_handler(messages: list[dict[str, str]]) -> ChunkExtractionResponse:
        prompt = messages[-1]["content"]
        scanned_prompts.append(prompt)
        return ChunkExtractionResponse(
            facts=[
                # Duplicate of base fact -> must be filtered out
                RawExtractedFact(
                    fact_type="decision",
                    content="Zatwierdzono udział w targach branżowych.",
                    utterance_codes=["U003"],
                    base_global_importance=0.8,
                ),
                # Invalid utterance code -> must be filtered out
                RawExtractedFact(
                    fact_type="risk",
                    content="Nieprawidłowy kod cytowania.",
                    utterance_codes=["U999"],
                    base_global_importance=0.6,
                ),
                # Genuine niche developer fact -> must be kept!
                RawExtractedFact(
                    fact_type="risk",
                    content="Ukryty dług techniczny w kolejce wymaga refaktoru przed deploymentem.",
                    utterance_codes=["U003", "U004"],
                    base_global_importance=0.65,
                ),
            ]
        )

    llm.register_handler(ChunkExtractionResponse, deep_handler)

    deep_facts = await run_role_deep_scan(
        chunks=chunks,
        chunk_embeddings=chunk_embeddings,
        base_facts=base_facts,
        role=dev_role,
        glossary=[],
        llm=llm,
        embed_model="bge-m3",
        chat_model="qwen3:4b",
        top_k=1,
        enable_embeddings=True,
    )

    assert len(scanned_prompts) == 1
    # Selected developer-relevant chunk #1 rather than marketing chunk #0.
    assert "Chunk #1" in scanned_prompts[0]
    assert len(deep_facts) == 1
    assert deep_facts[0].scope == "role_deep_scan"
    assert deep_facts[0].role_hash == expected_hash
    assert deep_facts[0].utterance_codes == ["U003", "U004"]

    # Also test keyword fallback mode (enable_embeddings=False)
    scanned_prompts.clear()
    deep_facts_kw = await run_role_deep_scan(
        chunks=chunks,
        chunk_embeddings={},
        base_facts=base_facts,
        role=dev_role,
        glossary=[],
        llm=llm,
        embed_model="bge-m3",
        chat_model="qwen3:4b",
        top_k=1,
        enable_embeddings=False,
    )
    assert len(scanned_prompts) == 1
    assert "Chunk #1" in scanned_prompts[0]
    assert len(deep_facts_kw) == 1
    assert deep_facts_kw[0].role_hash == expected_hash


@pytest.mark.asyncio
async def test_extractor_strips_decision_prefix_and_normalizes_polish_null_sentinels() -> None:
    for sentinel in (
        "nieokreślony",
        "Nieokreślona",
        "nieokreślone",
        "niepodany",
        "nie podano",
        "brak terminu",
        "unspecified",
        "not specified",
        "unknown",
        "TBD",
        "—",
    ):
        assert _normalize_optional_str(sentinel) is None

    assert _strip_decision_prefix("Decyzja: przesuwamy KSeF na przyszły rok.") == (
        "Przesuwamy KSeF na przyszły rok."
    )
    assert _strip_decision_prefix("Decision - Approve AWS RDS budget") == (
        "Approve AWS RDS budget"
    )

    chunk = Chunk(
        chunk_index=0,
        utterance_codes=["U001", "U002"],
        text=(
            "[U001] Anna: Decyzja: KSeF przesuwamy na przyszły rok.\n"
            "[U002] Marek: Zaktualizuję dokumentację API."
        ),
        token_estimate=35,
    )
    llm = MockLLMClient()
    llm.register_handler(
        ChunkExtractionResponse,
        lambda _msgs: ChunkExtractionResponse(
            facts=[
                RawExtractedFact(
                    fact_type="decision",
                    content="Decyzja: Przesunięcie wdrożenia KSeF na przyszły rok.",
                    owner="nieokreślony",
                    deadline="brak terminu",
                    utterance_codes=["U001"],
                    base_global_importance=0.9,
                ),
                RawExtractedFact(
                    fact_type="action_item",
                    content="Marek zaktualizuje dokumentację API.",
                    owner="Marek",
                    deadline="nie podano",
                    utterance_codes=["U002"],
                    base_global_importance=0.82,
                ),
            ]
        ),
    )

    facts = await extract_chunk_facts(chunk, glossary=[], llm=llm, model="qwen3:4b")
    assert len(facts) == 2
    dec = next(f for f in facts if f.fact_type == "decision")
    act = next(f for f in facts if f.fact_type == "action_item")
    assert dec.content == "Przesunięcie wdrożenia KSeF na przyszły rok."
    assert dec.owner is None
    assert dec.deadline is None
    assert act.owner == "Marek"
    assert act.deadline is None


@pytest.mark.asyncio
async def test_reducer_deduplicates_same_owner_action_items_without_false_merges() -> None:
    assert _owners_match("Marek", "Marek (Tech Lead)") is True
    assert _owners_match("Marek", "Marka") is True
    assert _owners_match("Kasia (Sales)", "Kasi") is True
    assert _owners_match("Marek", "Marcin") is False
    assert _owners_match("Zespół SRE", "Zespół QA") is False

    class _ControlledActionEmbedMock(MockLLMClient):
        async def embed_batch(self, texts: list[str], *, model: str | None = None):
            self.embed_calls += 1
            # 0 & 1: stub + concrete recap for Marek (cosine 0.60, merged via stub+topic rule)
            # 2 & 3: same-owner Kasia tasks with cosine 0.70 + shared topic (merged via 0.66 rule)
            # 4 & 5: Marek's two distinct tasks with conflicting deadlines (NOT merged!)
            return [
                [1.0, 0.0, 0.0, 0.0],
                [0.60, 0.80, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.70, float(np.sqrt(1.0 - 0.70**2))],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.72, 0.0, float(np.sqrt(1.0 - 0.72**2))],
            ]

    facts = [
        ExtractedFact(
            id="a-stub",
            fact_type="action_item",
            content="Marek, wpiszesz to do sprintu?",
            owner="Marek",
            deadline=None,
            utterance_codes=["U012"],
            base_global_importance=0.72,
        ),
        ExtractedFact(
            id="a-recap",
            fact_type="action_item",
            content="Marek doda poprawkę wycieku pamięci K8s do bieżącego sprintu.",
            owner="Marek (Tech Lead)",
            deadline="do piątku 18 października",
            utterance_codes=["U089"],
            base_global_importance=0.88,
        ),
        ExtractedFact(
            id="k-mid",
            fact_type="action_item",
            content="Kasia przygotuje ofertę cenową dla klienta NovaMart.",
            owner="Kasia",
            deadline="czwartek",
            utterance_codes=["U030"],
            base_global_importance=0.80,
        ),
        ExtractedFact(
            id="k-end",
            fact_type="action_item",
            content="Kasia (Sales) wyśle zaktualizowaną ofertę NovaMart z warunkami SLA.",
            owner="Kasia (Sales)",
            deadline="do czwartku 17 października do 14:00",
            utterance_codes=["U091"],
            base_global_importance=0.86,
        ),
        ExtractedFact(
            id="m-ssl",
            fact_type="action_item",
            content="Marek sprawdzi wygasający certyfikat SSL na środowisku produkcyjnym.",
            owner="Marek",
            deadline="do środy",
            utterance_codes=["U041"],
            base_global_importance=0.84,
        ),
        ExtractedFact(
            id="m-rds",
            fact_type="action_item",
            content="Marek skonfiguruje replikę bazy danych AWS RDS przed weekendem.",
            owner="Marek",
            deadline="do poniedziałku",
            utterance_codes=["U055"],
            base_global_importance=0.83,
        ),
    ]

    llm = _ControlledActionEmbedMock()
    reduced, _ = await reduce_and_deduplicate_facts(
        facts=facts,
        llm=llm,
        embed_model="bge-m3",
        chat_model="qwen3:4b",
        enable_embeddings=True,
        sim_threshold=0.84,
        auto_merge_threshold=0.93,
    )

    assert len(reduced) == 4
    sprint_merged = next(f for f in reduced if "wycieku pamięci K8s" in f.content)
    assert sprint_merged.utterance_codes == ["U012", "U089"]
    assert sprint_merged.owner == "Marek (Tech Lead)"
    assert sprint_merged.deadline == "do piątku 18 października"
    assert not sprint_merged.content.endswith("?")

    novamart_merged = next(f for f in reduced if "NovaMart" in f.content)
    assert novamart_merged.utterance_codes == ["U030", "U091"]
    assert novamart_merged.deadline == "do czwartku 17 października do 14:00"
    assert "warunkami SLA" in novamart_merged.content

    # Marek's two distinct tasks (SSL vs RDS, different deadlines) remain separate!
    assert any("certyfikat SSL" in f.content for f in reduced)
    assert any("AWS RDS" in f.content for f in reduced)


@pytest.mark.asyncio
async def test_extractor_numeric_guard_sentence_scoped_deadlines_and_1st_person_cleanup() -> None:
    chunk_text = (
        "[U019] Kasia: NovaMart chce podpisać aneks na 320 tys. PLN rocznie.\n"
        "[U031] Piotr: Mamy sporo pracy w infrastrukturze dla dużych klientów.\n"
        "[U036] Anna: Stabilność na 25 października, a faktury zbiorcze w listopadzie.\n"
        "[U049] Anna: Piotr do wtorku zamyka dyżur on-call i wysyła mi dane. "
        "Kasia wysyła dziś prośbę do NovaMart. Ja biorę na siebie rozmowę z CFO."
    )
    assert _has_ungrounded_metric_number("200000 PLN miesięczny koszt infrastruktury", chunk_text)
    assert not _has_ungrounded_metric_number(
        "Aneks NovaMart na 320 tysięcy złotych rocznie",
        chunk_text,
    )
    assert (
        _clear_conflicting_decision_deadline(
            "Wypuśczenie faktur zbiorczych w listopadzie",
            "do 25 października",
        )
        is None
    )
    assert (
        _clear_conflicting_decision_deadline(
            "Wypuśczenie stabilności na 25 października",
            "do 25 października",
        )
        == "do 25 października"
    )
    assert _clean_first_person_phrasing(
        "Anna biorę na siebie potwierdzenie budżetu na replikę"
    ) == "Anna odpowiada za potwierdzenie budżetu na replikę"
    assert _clean_first_person_phrasing(
        "Piotr wysyła mi dane do rewizji widełek"
    ) == "Piotr wysyła dane do rewizji widełek"

    # Multi-sentence recap: Anna's sentence has NO deadline -> must NOT inherit Piotr's "do wtorku"!
    _owner, anna_dl = extract_action_owner_and_deadline(
        "Anna odpowiada za rozmowę z CFO.",
        speaker="Anna",
        utterance_text=(
            "Piotr do wtorku zamyka dyżur on-call i wysyła mi dane. "
            "Kasia wysyła dziś prośbę do NovaMart. Ja biorę na siebie rozmowę z CFO."
        ),
    )
    assert anna_dl is None

    chunk = Chunk(
        chunk_index=0,
        utterance_codes=["U019", "U031", "U036", "U049"],
        text=chunk_text,
        token_estimate=90,
    )
    llm = MockLLMClient()
    llm.register_handler(
        ChunkExtractionResponse,
        lambda _msgs: ChunkExtractionResponse(
            facts=[
                RawExtractedFact(
                    fact_type="metric",
                    content="200000 PLN miesięczny koszt infrastruktury dla NovaMart",
                    utterance_codes=["U031"],
                    base_global_importance=0.75,
                ),
                RawExtractedFact(
                    fact_type="metric",
                    content="320 tysięcy złotych rocznie",
                    utterance_codes=["U019"],
                    base_global_importance=0.85,
                ),
                RawExtractedFact(
                    fact_type="decision",
                    content="Wypuśczenie faktur zbiorczych w listopadzie",
                    deadline="do 25 października",
                    utterance_codes=["U036"],
                    base_global_importance=0.88,
                ),
            ]
        ),
    )

    facts = await extract_chunk_facts(chunk, glossary=[], llm=llm, model="qwen3:4b")
    assert len(facts) == 2
    assert not any("200000" in f.content for f in facts)
    novamart = next(f for f in facts if f.fact_type == "metric")
    assert "NovaMart" in novamart.content
    assert "320" in novamart.content
    dec = next(f for f in facts if f.fact_type == "decision")
    assert dec.deadline is None


@pytest.mark.asyncio
async def test_reducer_merges_adjacent_stub_and_soft_weekday_same_topic_actions() -> None:
    facts = [
        ExtractedFact(
            id="m-stub",
            fact_type="action_item",
            content="Marek wyśle do sprintu",
            owner="Marek",
            deadline="na Q4",
            utterance_codes=["U017"],
            base_global_importance=0.80,
        ),
        ExtractedFact(
            id="m-full",
            fact_type="action_item",
            content="Marek rozpisuje jutro zadania na PgBouncer, indeksy i replikę bazy",
            owner="Marek",
            deadline="do jutra",
            utterance_codes=["U018"],
            base_global_importance=0.88,
        ),
        ExtractedFact(
            id="k-mid",
            fact_type="action_item",
            content="Kasia wyśle do CFO NovaMart przykładową fakturę i listę wymogów",
            owner="Kasia",
            deadline="do piątku",
            utterance_codes=["U024"],
            base_global_importance=0.78,
        ),
        ExtractedFact(
            id="k-recap",
            fact_type="action_item",
            content="Kasia wysyła dziś prośbę do NovaMart o wymogi prawne faktur w Czechach",
            owner="Kasia",
            deadline="dziś",
            utterance_codes=["U049"],
            base_global_importance=0.86,
        ),
        ExtractedFact(
            id="a-mid",
            fact_type="action_item",
            content="Anna skonsultuje faktury z księgowością zewnętrzną i działem prawnym",
            owner="Anna",
            deadline="do piątku",
            utterance_codes=["U024"],
            base_global_importance=0.76,
        ),
        ExtractedFact(
            id="a-recap",
            fact_type="action_item",
            content=(
                "Anna odpowiada za konsultację prawną w sprawie Czech i KSeF oraz rozmowę z CFO"
            ),
            owner="Anna",
            deadline="do wtorku",
            utterance_codes=["U049"],
            base_global_importance=0.88,
        ),
    ]

    llm = MockLLMClient()
    reduced, _ = await reduce_and_deduplicate_facts(
        facts=facts,
        llm=llm,
        embed_model="bge-m3",
        chat_model="qwen3:4b",
        enable_embeddings=False,
    )
    assert len(reduced) == 3
    by_owner = {f.owner: f for f in reduced}
    assert by_owner["Marek"].utterance_codes == ["U017", "U018"]
    assert "PgBouncer" in by_owner["Marek"].content
    assert by_owner["Kasia"].utterance_codes == ["U024", "U049"]
    assert by_owner["Anna"].utterance_codes == ["U024", "U049"]


@pytest.mark.asyncio
async def test_extractor_sanitizes_invented_calendar_years_and_recovers_relative_deadline() -> None:
    # Direct helper checks for _sanitize_invented_years
    pl_content, pl_dl = _sanitize_invented_years(
        "Redesign wizarda onboardingu przesunięty na Q1 2024.",
        "Q1 2024",
        "Redesign wizarda onboardingu przesuwamy na Q1 przyszłego roku.",
    )
    assert pl_content == "Redesign wizarda onboardingu przesunięty na Q1 przyszłego roku."
    assert pl_dl is None

    en_content, _ = _sanitize_invented_years(
        "Onboarding wizard redesign moved to Q1 2024.",
        None,
        "We are moving the onboarding wizard redesign to Q1 next year.",
    )
    assert en_content == "Onboarding wizard redesign moved to Q1 next year."

    stripped_content, _ = _sanitize_invented_years(
        "Redesign wizarda przesunięty na Q2 2024.",
        None,
        "Redesign wizarda przesuwamy na Q2.",
    )
    assert stripped_content == "Redesign wizarda przesunięty na Q2."

    kept_content, kept_dl = _sanitize_invented_years(
        "Wdrożenie KSeF zaplanowane na Q1 2026.",
        "Q1 2026",
        "Wdrożenie KSeF planujemy na Q1 2026.",
    )
    assert kept_content == "Wdrożenie KSeF zaplanowane na Q1 2026."
    assert kept_dl == "Q1 2026"

    _, iso_dl = _sanitize_invented_years(
        "Kasia wysyła prośbę do NovaMart.",
        "2023-10-05",
        "Kasia wysyła dziś prośbę do NovaMart.",
    )
    assert iso_dl is None

    # End-to-end chunk extraction: Q1 2024 -> Q1 przyszłego roku; 2023-10-05 -> "dziś"
    chunk = Chunk(
        chunk_index=0,
        utterance_codes=["U014", "U049"],
        text=(
            "[U014] Anna: Redesign wizarda onboardingu przesuwamy na Q1 przyszłego roku.\n"
            "[U049] Anna: Piotr do wtorku zamyka dyżur on-call i wysyła mi dane. "
            "Kasia wysyła dziś prośbę do NovaMart o wymogi prawne faktur w Czechach. "
            "Ja biorę na siebie rozmowę z CFO."
        ),
        token_estimate=85,
    )

    seen_sys_prompts: list[str] = []

    def _handler(messages: list[dict[str, str]]) -> ChunkExtractionResponse:
        seen_sys_prompts.append(messages[0]["content"])
        return ChunkExtractionResponse(
            facts=[
                RawExtractedFact(
                    fact_type="decision",
                    content="Redesign wizarda onboardingu przesunięty na Q1 2024.",
                    owner=None,
                    deadline="Q1 2024",
                    utterance_codes=["U014"],
                    base_global_importance=0.88,
                ),
                RawExtractedFact(
                    fact_type="action_item",
                    content="Kasia wyśle prośbę do NovaMart o wymogi prawne faktur w Czechach.",
                    owner="Kasia",
                    deadline="2023-10-05",
                    utterance_codes=["U049"],
                    base_global_importance=0.86,
                ),
            ]
        )

    llm = MockLLMClient()
    llm.register_handler(ChunkExtractionResponse, _handler)

    facts = await extract_chunk_facts(chunk, glossary=[], llm=llm, model="qwen3:4b")
    assert len(facts) == 2
    assert "NEVER invent calendar years" in seen_sys_prompts[0]

    dec = next(f for f in facts if f.fact_type == "decision")
    assert dec.content == "Redesign wizarda onboardingu przesunięty na Q1 przyszłego roku."
    assert "2024" not in dec.content
    assert dec.deadline is None

    act = next(f for f in facts if f.fact_type == "action_item")
    assert act.owner == "Kasia"
    assert act.deadline == "dziś"


@pytest.mark.asyncio
async def test_reducer_preserves_distinct_same_deadline_actions_and_merges_duplicate_risks() -> (
    None
):
    class _ControlledRiskAndActionMock(MockLLMClient):
        async def embed_batch(self, texts: list[str], *, model: str | None = None):
            self.embed_calls += 1
            # 0 & 1: Weronika's 2 distinct "jutro rano" actions (cos=0.64 < 0.74 -> SEPARATE)
            # 2 & 3: Marek's adjacent stub U017 + full U018 (cos=0.58 -> MERGED via stub rule)
            # 4 & 5: Duplicate BUG-402 risks (cos=0.62 -> MERGED via shared ticket BUG-402)
            # 6 & 7: Duplicate Data Science VAT delay risks (cos=0.88 >= 0.86 + >=3 stems -> MERGED)
            # 8: Unrelated risk (orthogonal -> SEPARATE)
            return [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.64, float(np.sqrt(1.0 - 0.64**2)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.58, float(np.sqrt(1.0 - 0.58**2)), 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.62, float(np.sqrt(1.0 - 0.62**2)), 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.88, float(np.sqrt(1.0 - 0.88**2)), 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ]

    facts = [
        ExtractedFact(
            id="w-ds",
            fact_type="action_item",
            content="Weronika umówi sync z liderem Data Science na jutro rano.",
            owner="Weronika",
            deadline="jutro rano",
            utterance_codes=["U032"],
            base_global_importance=0.84,
        ),
        ExtractedFact(
            id="w-freeze",
            fact_type="action_item",
            content=(
                "Weronika zamrozi oficjalnie prace nad nowym panelem analitycznym na Q1 "
                "i jutro rano zakomunikuje to dwóm klientom."
            ),
            owner="Weronika",
            deadline="jutro rano",
            utterance_codes=["U053"],
            base_global_importance=0.86,
        ),
        ExtractedFact(
            id="m-stub",
            fact_type="action_item",
            content="Marek wyśle do sprintu",
            owner="Marek",
            deadline="na Q4",
            utterance_codes=["U017"],
            base_global_importance=0.78,
        ),
        ExtractedFact(
            id="m-full",
            fact_type="action_item",
            content="Marek rozpisuje jutro zadania na PgBouncer, indeksy i replikę bazy.",
            owner="Marek",
            deadline="do jutra",
            utterance_codes=["U018"],
            base_global_importance=0.88,
        ),
        ExtractedFact(
            id="r-bug-short",
            fact_type="risk",
            content=(
                "Otwarty krytyczny błąd BUG-402 powoduje podwójne księgowanie wpłat z webhooków."
            ),
            utterance_codes=["U020"],
            base_global_importance=0.84,
        ),
        ExtractedFact(
            id="r-bug-detail",
            fact_type="risk",
            content=(
                "Krytyczny błąd BUG-402 wynika z braku klucza idempotencji w RabbitMQ "
                "(14 błędnych transakcji w zeszłym tygodniu) i grozi rozjechaniem sald."
            ),
            utterance_codes=["U022"],
            base_global_importance=0.90,
        ),
        ExtractedFact(
            id="r-vat-1",
            fact_type="risk",
            content=(
                "Opóźnienie dostarczenia specyfikacji podatku VAT przez zespół Data Science "
                "zablokuje faktury wielowalutowe."
            ),
            utterance_codes=["U030"],
            base_global_importance=0.82,
        ),
        ExtractedFact(
            id="r-vat-2",
            fact_type="risk",
            content="Opóźnienie w dostarczeniu specyfikacji VAT przez zespół Data Science.",
            utterance_codes=["U051"],
            base_global_importance=0.85,
        ),
        ExtractedFact(
            id="r-payflow",
            fact_type="risk",
            content="Ryzyko przegrania przetargu z konkurencją PayFlow z ceną niższą o 8%.",
            utterance_codes=["U010"],
            base_global_importance=0.86,
        ),
    ]

    llm = _ControlledRiskAndActionMock()
    reduced, _ = await reduce_and_deduplicate_facts(
        facts=facts,
        llm=llm,
        embed_model="bge-m3",
        chat_model="qwen3:4b",
        enable_embeddings=True,
    )

    # 9 -> 6: Weronika's 2 tasks STAY SEPARATE; Marek's stub merges; BUG-402 merges; VAT merges!
    assert len(reduced) == 6
    weronika_actions = [
        f for f in reduced if f.fact_type == "action_item" and f.owner == "Weronika"
    ]
    assert len(weronika_actions) == 2
    assert any("Data Science" in f.content for f in weronika_actions)
    assert any("panelem analitycznym" in f.content for f in weronika_actions)

    marek_merged = next(f for f in reduced if f.fact_type == "action_item" and f.owner == "Marek")
    assert marek_merged.utterance_codes == ["U017", "U018"]
    assert "PgBouncer" in marek_merged.content

    bug_risks = [f for f in reduced if f.fact_type == "risk" and "BUG-402" in f.content]
    assert len(bug_risks) == 1
    assert bug_risks[0].utterance_codes == ["U020", "U022"]
    assert "RabbitMQ" in bug_risks[0].content

    vat_risks = [f for f in reduced if f.fact_type == "risk" and "VAT" in f.content]
    assert len(vat_risks) == 1
    assert vat_risks[0].utterance_codes == ["U030", "U051"]

    # Also verify Weronika's 2 distinct "jutro rano" tasks stay separate in lexical-only mode!
    reduced_lex, _ = await reduce_and_deduplicate_facts(
        facts=facts[:2],
        llm=MockLLMClient(),
        embed_model="bge-m3",
        chat_model="qwen3:4b",
        enable_embeddings=False,
    )
    assert len(reduced_lex) == 2


def test_chunker_sentence_splits_oversized_monologue_utterance() -> None:
    sentences = [
        f"Zdanie numer {i} opisuje architekturę modułu płatności oraz testy wydajnościowe."
        for i in range(1, 25)
    ]
    monologue = Utterance(
        utterance_code="U001",
        seq_index=0,
        speaker="Marek",
        start_char=0,
        end_char=len(" ".join(sentences)),
        text=" ".join(sentences),
    )
    chunks = chunk_utterances([monologue], target_tokens=120, overlap_utterances=2)
    assert len(chunks) >= 3
    for idx, ch in enumerate(chunks):
        assert ch.chunk_index == idx
        assert ch.utterance_codes == ["U001"]
        assert ch.text.startswith("[U001] Marek: ")
        assert ch.token_estimate <= 120


@pytest.mark.asyncio
async def test_reducer_risk_complete_linkage_086_and_unified_embedding_text() -> None:
    from backend.app.pipeline.reducer import fact_embedding_text
    from backend.app.pipeline.scorer import fact_to_embedding_text

    sample_risk = ExtractedFact(
        id="r0",
        fact_type="risk",
        content="Opóźnienie migracji bazy danych produkcyjnej.",
        topic_tags=["DB"],
        utterance_codes=["U001"],
    )
    emb_txt = fact_embedding_text(sample_risk)
    assert not emb_txt.startswith("risk:")
    assert emb_txt == fact_to_embedding_text(sample_risk)

    class _ChainRiskMock(MockLLMClient):
        async def embed_batch(self, texts: list[str], *, model: str | None = None):
            self.embed_calls += 1
            # R0 & R1: cos = 0.85 (< 0.86) -> MUST NOT merge
            # R2, R3, R4: R2~R3 (0.90), R3~R4 (0.90), but R2~R4 (0.62) -> complete-linkage
            # prevents R4 from chaining into {R2, R3}!
            return [
                [1.0, 0.0, 0.0, 0.0],
                [0.85, float(np.sqrt(1.0 - 0.85**2)), 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.90, float(np.sqrt(1.0 - 0.90**2))],
                [0.0, 0.0, 0.62, float(np.sqrt(1.0 - 0.62**2))],
            ]

    risks = [
        ExtractedFact(
            id="r-low-a",
            fact_type="risk",
            content="Awaria klastra płatności webhook podczas obciążenia produkcji.",
            utterance_codes=["U001"],
        ),
        ExtractedFact(
            id="r-low-b",
            fact_type="risk",
            content="Awaria klastra płatności webhook w trakcie testów obciążenia.",
            utterance_codes=["U002"],
        ),
        ExtractedFact(
            id="r-chain-a",
            fact_type="risk",
            content="Opóźnienie dostarczenia specyfikacji podatku VAT dla faktur eksportowych.",
            utterance_codes=["U010"],
        ),
        ExtractedFact(
            id="r-chain-b",
            fact_type="risk",
            content="Opóźnienie dostarczenia specyfikacji podatku VAT dla faktur walutowych.",
            utterance_codes=["U011"],
        ),
        ExtractedFact(
            id="r-chain-c",
            fact_type="risk",
            content="Opóźnienie dostarczenia specyfikacji podatku VAT i certyfikacji celnej.",
            utterance_codes=["U012"],
        ),
    ]
    reduced, _ = await reduce_and_deduplicate_facts(
        facts=risks,
        llm=_ChainRiskMock(),
        embed_model="bge-m3",
        chat_model="qwen3:4b",
        enable_embeddings=True,
    )
    # R0 & R1 stay separate (0.85 < 0.86); R2 & R3 merge; R4 stays separate (complete-linkage)
    assert len(reduced) == 4


@pytest.mark.asyncio
async def test_extractor_deadlines_1st_person_verbs_multi_code_and_5digit_codes() -> None:
    # Explicit date ordered before relative day
    _, dl_explicit = extract_action_owner_and_deadline(
        "Marek przygotuje raport do 5 maja, a do jutra wyśle wstępny szkic."
    )
    assert dl_explicit == "do 5 maja"

    # Polish "w piątek" and bare "5 maja"
    _, dl_weekday = extract_action_owner_and_deadline("Spotkanie i oddanie projektu w piątek.")
    assert dl_weekday == "w piątek"
    _, dl_bare = extract_action_owner_and_deadline("Oddanie finalnej dokumentacji 5 maja.")
    assert dl_bare == "5 maja"

    # Expanded 1st-person Polish verbs (diacritic + ASCII)
    for phrase in (
        "Porozmawiam z klientem w tej sprawie.",
        "Podeślę zaktualizowany kosztorys.",
        "Dowiozę poprawkę przed testami.",
        "Podesle plik i dowioze testy w piatek.",
    ):
        owner, _ = extract_action_owner_and_deadline(
            "Przygotować i wysłać materiały dla klienta.",
            speaker="Tomek",
            utterance_text=phrase,
        )
        assert owner == "Tomek"

    # Multi-code Q+A citation inspects codes[1] + 5-digit U10000 code + think forwarding
    chunk = Chunk(
        chunk_index=0,
        utterance_codes=["U9999", "U10000"],
        text=(
            "[U9999] Anna: Kto przygotuje analizę kosztów chmury?\n"
            "[U10000] Marek: Podeślę pełną analizę kosztów chmury w piątek."
        ),
        token_estimate=40,
    )
    seen_sys: list[str] = []

    def _handler(msgs: list[dict[str, str]]) -> ChunkExtractionResponse:
        seen_sys.append(msgs[0]["content"])
        return ChunkExtractionResponse(
            facts=[
                RawExtractedFact(
                    fact_type="action_item",
                    content="Przygotować i przesłać pełną analizę kosztów chmury.",
                    owner=None,
                    deadline=None,
                    utterance_codes=["U9999", "U10000"],
                    base_global_importance=0.85,
                )
            ]
        )

    llm = MockLLMClient()
    llm.register_handler(ChunkExtractionResponse, _handler)
    facts = await extract_chunk_facts(chunk, glossary=[], llm=llm, model="qwen3:4b", think=False)
    assert len(facts) == 1
    assert facts[0].utterance_codes == ["U9999", "U10000"]
    assert facts[0].owner == "Marek"
    assert facts[0].deadline == "w piątek"
    assert "8-12" in seen_sys[0]
    assert "Q+A" in seen_sys[0]
    assert llm.call_log[0]["think"] is False


@pytest.mark.asyncio
async def test_deep_scan_reuses_extractor_guards_and_cosine_dedup() -> None:
    dev_role = next(r for r in PRESET_ROLES if r.id == "preset-dev")
    chunks = [
        Chunk(
            chunk_index=0,
            utterance_codes=["U001", "U002"],
            text=(
                "[U001] Marek: Architektura API wymaga usunięcia wycieku pamięci.\n"
                "[U002] Anna: Decyzja: przesuwamy migrację na Q1 przyszłego roku."
            ),
            token_estimate=40,
        )
    ]
    base_facts = [
        ExtractedFact(
            id="b1",
            scope="base",
            fact_type="discussion_point",
            content="Konieczność usunięcia wycieku pamięci w architekturze API.",
            utterance_codes=["U001"],
        )
    ]

    class _DeepDedupMock(MockLLMClient):
        async def embed_batch(self, texts: list[str], *, model: str | None = None):
            self.embed_calls += 1
            vecs: list[list[float]] = []
            for t in texts:
                if "wyciek" in t.lower():
                    vecs.append([1.0, 0.0])
                else:
                    vecs.append([0.0, 1.0])
            return vecs

    llm = _DeepDedupMock()
    llm.register_handler(
        ChunkExtractionResponse,
        lambda _msgs: ChunkExtractionResponse(
            facts=[
                # Hallucinated metric -> dropped by _has_ungrounded_metric_number
                RawExtractedFact(
                    fact_type="metric",
                    content="Koszt infrastruktury wynosi 999999 PLN miesięcznie.",
                    utterance_codes=["U001"],
                    base_global_importance=0.7,
                ),
                # Paraphrased semantic duplicate of base fact b1 -> dropped by cosine dedup
                RawExtractedFact(
                    fact_type="discussion_point",
                    content="Trzeba naprawić problem z wyciekiem pamięci w serwisie.",
                    utterance_codes=["U001"],
                    base_global_importance=0.7,
                ),
                # Genuine decision with prefix + invented year -> sanitized cleanly
                RawExtractedFact(
                    fact_type="decision",
                    content="Decyzja: Przesunięcie migracji na Q1 2024.",
                    deadline="Q1 2024",
                    utterance_codes=["U002"],
                    base_global_importance=0.9,
                ),
            ]
        ),
    )
    deep_facts = await run_role_deep_scan(
        chunks=chunks,
        chunk_embeddings={0: [1.0, 0.0]},
        base_facts=base_facts,
        base_fact_embeddings={"b1": [1.0, 0.0]},
        role=dev_role,
        glossary=[],
        llm=llm,
        embed_model="bge-m3",
        chat_model="qwen3:4b",
        enable_embeddings=True,
        think=False,
    )
    assert len(deep_facts) == 1
    assert deep_facts[0].content == "Przesunięcie migracji na Q1 przyszłego roku."
    assert deep_facts[0].deadline is None
    chat_entry = next(e for e in llm.call_log if e["method"] == "chat_json")
    assert chat_entry["think"] is False


@pytest.mark.asyncio
async def test_baseline_uses_detected_language_and_forwards_think() -> None:
    llm = MockLLMClient()
    pm_role = next(r for r in PRESET_ROLES if r.id == "preset-pm")
    utts = _make_utterances(2)
    doc = await run_baseline_minutes(
        utterances=utts,
        meeting_title="Weekly Sync",
        role=pm_role,
        glossary=[],
        config=PipelineConfig(mode="baseline", output_language="auto", model_profile="fast_4gb"),
        llm=llm,
        think=False,
        detected_language="en",
    )
    assert doc.output_language == "en"
    assert llm.call_log[0]["think"] is False
