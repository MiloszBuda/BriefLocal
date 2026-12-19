"""Unit and end-to-end tests for Stages 5-8 and PipelineOrchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.app.config import Settings
from backend.app.db.database import Database
from backend.app.db.repositories import MeetingRepository, RoleRepository
from backend.app.llm.mock_client import MockLLMClient
from backend.app.models.schemas import (
    ActionItem,
    BulletItem,
    ExtractedFact,
    GlossaryTerm,
    MinutesDocument,
    ParsedTranscript,
    PipelineConfig,
    ProgressEvent,
    RoleProfile,
    Utterance,
)
from backend.app.pipeline.extractor import ChunkExtractionResponse, RawExtractedFact
from backend.app.pipeline.orchestrator import PipelineOrchestrator
from backend.app.pipeline.scorer import (
    ScoredFact,
    _BatchRoleScoreResult,
    _FactRoleScoreItem,
    compute_heuristic_global_importance,
    score_facts,
)
from backend.app.pipeline.selector import SelectedFact, select_facts_with_quotas
from backend.app.pipeline.synthesizer import (
    _is_prompt_echo_or_placeholder,
    _reconcile_minutes_document,
    _SynthesizedActionItem,
    _SynthesizedBullet,
    _SynthesizedMinutesPayload,
    resolve_output_language,
    synthesize_minutes,
)
from backend.app.pipeline.verifier import (
    _BatchVerificationResult,
    _BulletJudgment,
    ground_and_verify_deterministic,
    verify_minutes_document,
)


def _sample_utterances() -> list[Utterance]:
    lines = [
        (
            "U001",
            "Anna",
            0.0,
            12.0,
            "Ustaliliśmy, że migracja API do nowej architektury mikroserwisów rusza 15.05.",
        ),
        (
            "U002",
            "Marek",
            12.5,
            25.0,
            "Przygotuję specyfikację API oraz plan deploymentu na środowisko staging do piątku.",
        ),
        (
            "U003",
            "Kasia",
            26.0,
            39.0,
            "Klient zgłosił ryzyko przekroczenia budżetu 50000 PLN i pyta o terminy wydań w Q3.",
        ),
        (
            "U004",
            "Tomasz",
            40.0,
            52.0,
            "Dług techniczny w module CI/CD spowalnia testy i wymaga refaktoringu pipeline'u.",
        ),
        (
            "U005",
            "Anna",
            53.0,
            65.0,
            "Decyzja: priorytetem roadmapy jest feedback klientów i stabilizacja wydania v2.",
        ),
    ]
    utts: list[Utterance] = []
    offset = 0
    for idx, (code, speaker, s_sec, e_sec, text) in enumerate(lines):
        line = f"[{code}] {speaker}: {text}"
        start_char = offset
        end_char = start_char + len(line)
        utts.append(
            Utterance(
                utterance_code=code,
                seq_index=idx,
                speaker=speaker,
                start_sec=s_sec,
                end_sec=e_sec,
                start_char=start_char,
                end_char=end_char,
                text=text,
            )
        )
        offset = end_char + 1
    return utts


def _sample_parsed_transcript() -> ParsedTranscript:
    utts = _sample_utterances()
    canonical = "\n".join(f"[{u.utterance_code}] {u.speaker}: {u.text}" for u in utts)
    return ParsedTranscript(
        source_format="txt",
        detected_language="mixed",
        canonical_text=canonical,
        utterances=utts,
    )


def _pm_role() -> RoleProfile:
    return RoleProfile(
        id="preset-pm",
        name="Product Manager",
        is_preset=True,
        focus_topics=["roadmapa", "priorytety", "terminy wydań", "feedback klientów"],
        deprioritize=["dług techniczny", "CI/CD", "refaktoring"],
        always_include=["decision", "action_item", "risk"],
        detail_level="medium",
        max_bullets=10,
    )


def _dev_role() -> RoleProfile:
    return RoleProfile(
        id="preset-dev",
        name="Software Developer",
        is_preset=True,
        focus_topics=["architektura", "API", "dług techniczny", "deployment", "CI/CD"],
        deprioritize=["budżet", "sprzedaż"],
        always_include=["decision", "action_item", "risk"],
        detail_level="high",
        max_bullets=10,
    )


# ---------------------------------------------------------------------------
# Stage 5: Scorer tests
# ---------------------------------------------------------------------------


def test_heuristic_global_importance_and_consensus_bonus() -> None:
    dec = ExtractedFact(
        id="f-dec",
        fact_type="decision",
        content="Zatwierdzono architekturę.",
        utterance_codes=["U001"],
    )
    act_full = ExtractedFact(
        id="f-act-full",
        fact_type="action_item",
        content="Wdrożyć staging.",
        owner="Marek",
        deadline="piątek",
        utterance_codes=["U002"],
    )
    act_owner = ExtractedFact(
        id="f-act-owner",
        fact_type="action_item",
        content="Napisać dokumentację.",
        owner="Marek",
        utterance_codes=["U002"],
    )
    act_plain = ExtractedFact(
        id="f-act-plain",
        fact_type="action_item",
        content="Sprawdzić logi.",
        utterance_codes=["U002"],
    )
    risk = ExtractedFact(
        id="f-risk",
        fact_type="risk",
        content="Opóźnienie dostawcy.",
        utterance_codes=["U003"],
    )
    metric = ExtractedFact(
        id="f-metric",
        fact_type="metric",
        content="Budżet 50k PLN.",
        utterance_codes=["U003"],
    )
    question = ExtractedFact(
        id="f-q",
        fact_type="open_question",
        content="Czy mamy zgodę klienta?",
        utterance_codes=["U003"],
    )
    disc_single = ExtractedFact(
        id="f-disc1",
        fact_type="discussion_point",
        content="Omówiono backlog.",
        utterance_codes=["U004"],
    )
    disc_multi = ExtractedFact(
        id="f-disc6",
        fact_type="discussion_point",
        content="Omówiono backlog szerzej.",
        utterance_codes=["U001", "U002", "U003", "U004", "U005", "U006"],
    )

    assert compute_heuristic_global_importance(dec) == pytest.approx(0.85)
    assert compute_heuristic_global_importance(act_full) == pytest.approx(0.88)
    assert compute_heuristic_global_importance(act_owner) == pytest.approx(0.78)
    assert compute_heuristic_global_importance(act_plain) == pytest.approx(0.70)
    assert compute_heuristic_global_importance(risk) == pytest.approx(0.78)
    assert compute_heuristic_global_importance(metric) == pytest.approx(0.65)
    assert compute_heuristic_global_importance(question) == pytest.approx(0.60)
    assert compute_heuristic_global_importance(disc_single) == pytest.approx(0.45)
    # Multi-utterance consensus bonus is capped at +0.10 (0.45 + 0.10 = 0.55)
    assert compute_heuristic_global_importance(disc_multi) == pytest.approx(0.55)


async def test_score_facts_hybrid_embeddings_lexical_and_llm_blending() -> None:
    settings = Settings(w_heur=0.6, w_llm_global=0.4, w_emb=0.5, w_llm_role=0.5)
    llm = MockLLMClient()
    role = _pm_role()

    facts = [
        ExtractedFact(
            id="f-pm",
            fact_type="discussion_point",
            content="Priorytety roadmapy, terminy wydań i feedback klientów dla v2.",
            topic_tags=["roadmapa", "priorytety", "feedback klientów"],
            utterance_codes=["U005"],
            base_global_importance=0.60,
        ),
        ExtractedFact(
            id="f-dev",
            fact_type="discussion_point",
            content="Dług techniczny i refaktoring CI/CD w module testów.",
            topic_tags=["dług techniczny", "CI/CD"],
            utterance_codes=["U004"],
            base_global_importance=0.50,
        ),
    ]

    # 1) Embeddings ON, LLM scoring OFF -> single batched embed_batch call
    scored_emb = await score_facts(
        facts,
        role,
        settings,
        llm,
        enable_embeddings=True,
        enable_llm_scoring=False,
    )
    assert llm.embed_calls == 1
    assert llm.chat_json_calls == 0
    by_id = {sf.fact.id: sf for sf in scored_emb}
    assert by_id["f-pm"].role_relevance > by_id["f-dev"].role_relevance
    # Verify exact global_importance blending math: 0.6 * 0.45 + 0.4 * 0.60 = 0.51
    assert by_id["f-pm"].global_importance == pytest.approx(0.51, abs=1e-4)
    assert 0.0 <= by_id["f-dev"].role_relevance <= 1.0

    # 2) Embeddings OFF (lexical fallback), LLM scoring OFF -> zero embed calls
    llm_lex = MockLLMClient()
    scored_lex = await score_facts(
        facts,
        role,
        settings,
        llm_lex,
        enable_embeddings=False,
        enable_llm_scoring=False,
    )
    assert llm_lex.embed_calls == 0
    lex_by_id = {sf.fact.id: sf for sf in scored_lex}
    assert lex_by_id["f-pm"].role_relevance > lex_by_id["f-dev"].role_relevance
    assert lex_by_id["f-pm"].role_relevance >= 0.6

    # 3) Embeddings ON + LLM scoring ON with deterministic handler
    llm_hybrid = MockLLMClient()
    llm_hybrid.register_handler(
        _BatchRoleScoreResult,
        lambda _msgs: _BatchRoleScoreResult(
            scores=[
                _FactRoleScoreItem(fact_id="f-pm", role_relevance=0.95),
                _FactRoleScoreItem(fact_id="f-dev", role_relevance=0.10),
            ]
        ),
    )
    scored_hybrid = await score_facts(
        facts,
        role,
        settings,
        llm_hybrid,
        enable_embeddings=True,
        enable_llm_scoring=True,
    )
    hyb_by_id = {sf.fact.id: sf for sf in scored_hybrid}
    assert hyb_by_id["f-pm"].llm_role == pytest.approx(0.95)
    expected_pm = 0.5 * hyb_by_id["f-pm"].embedding_role + 0.5 * 0.95
    assert hyb_by_id["f-pm"].role_relevance == pytest.approx(expected_pm, abs=1e-3)


# ---------------------------------------------------------------------------
# Stage 6: Quota Selector tests
# ---------------------------------------------------------------------------


def test_quota_selection_never_drops_global_decisions_and_marks_both() -> None:
    tight_role = RoleProfile(
        id="tight",
        name="Tight Executive",
        focus_topics=["strategia", "ROI"],
        always_include=["decision", "action_item"],
        detail_level="low",
        max_bullets=3,  # Intentionally smaller than the 4 critical global facts!
    )

    def _mk(
        fid: str,
        ftype: Any,
        g: float,
        r: float,
    ) -> ScoredFact:
        return ScoredFact(
            fact=ExtractedFact(
                id=fid,
                fact_type=ftype,
                content=f"Fact {fid}",
                utterance_codes=["U001"],
                base_global_importance=g,
            ),
            global_importance=g,
            role_relevance=r,
            heuristic_global=g,
            llm_global=g,
            embedding_role=r,
        )

    scored = [
        _mk("d1", "decision", 0.92, 0.85),  # Global + top role -> "both"
        _mk("d2", "decision", 0.88, 0.20),  # Global only
        _mk("d3", "decision", 0.85, 0.30),  # Global only
        _mk("a1", "action_item", 0.80, 0.15),  # Global only
        _mk("disc-low", "discussion_point", 0.40, 0.90),  # Exceeds tight max_bullets
    ]

    selected = select_facts_with_quotas(
        scored,
        tight_role,
        global_threshold=0.72,
        role_threshold=0.55,
    )
    selected_ids = {s.fact.id for s in selected}
    # All 4 critical global facts MUST survive even though max_bullets=3!
    assert {"d1", "d2", "d3", "a1"}.issubset(selected_ids)
    sel_map = {s.fact.id: s for s in selected}
    assert sel_map["d1"].inclusion_reason == "both"
    assert sel_map["d1"].in_for_you is True
    assert sel_map["d2"].inclusion_reason == "global_quota"
    assert sel_map["d2"].in_for_you is False


def test_quota_selection_role_budget_and_supplemental_fill() -> None:
    role = _dev_role().model_copy(update={"max_bullets": 6})
    scored = [
        ScoredFact(
            fact=ExtractedFact(
                id="d1",
                fact_type="decision",
                content="Decyzja globalna o wdrożeniu.",
                utterance_codes=["U001"],
            ),
            global_importance=0.90,
            role_relevance=0.40,
            heuristic_global=0.85,
            llm_global=0.95,
            embedding_role=0.40,
        ),
        ScoredFact(
            fact=ExtractedFact(
                id="dev-topic",
                fact_type="discussion_point",
                content="Architektura API i CI/CD.",
                utterance_codes=["U004"],
            ),
            global_importance=0.45,
            role_relevance=0.88,
            heuristic_global=0.45,
            llm_global=0.45,
            embedding_role=0.88,
        ),
        ScoredFact(
            fact=ExtractedFact(
                id="supp-metric",
                fact_type="metric",
                content="Latency p99 wynosi 120ms.",
                utterance_codes=["U002"],
            ),
            global_importance=0.65,
            role_relevance=0.30,
            heuristic_global=0.65,
            llm_global=0.65,
            embedding_role=0.30,
        ),
    ]

    selected = select_facts_with_quotas(
        scored,
        role,
        global_threshold=0.72,
        role_threshold=0.55,
    )
    sel_map = {s.fact.id: s for s in selected}
    assert sel_map["d1"].inclusion_reason == "global_quota"
    assert sel_map["dev-topic"].inclusion_reason == "role_quota"
    assert sel_map["dev-topic"].in_for_you is True
    assert sel_map["dev-topic"].section_hint == "for_you"
    assert sel_map["supp-metric"].inclusion_reason == "global_quota"
    assert sel_map["supp-metric"].section_hint == "other_topics"


# ---------------------------------------------------------------------------
# Stage 7: Synthesizer tests
# ---------------------------------------------------------------------------


def test_resolve_output_language_mappings() -> None:
    assert resolve_output_language("auto", "pl") == "pl"
    assert resolve_output_language("auto", "mixed") == "pl"
    assert resolve_output_language("auto", "en") == "en"
    assert resolve_output_language("en", "pl") == "en"
    assert resolve_output_language("pl", "en") == "pl"


async def test_synthesize_minutes_preserves_provenance_and_deep_scan_flag() -> None:
    llm = MockLLMClient()
    role = _dev_role()

    selected = [
        SelectedFact(
            fact=ExtractedFact(
                id="f1",
                fact_type="decision",
                content="Migracja API rusza 15.05.",
                topic_tags=["API", "architektura"],
                utterance_codes=["U001"],
            ),
            global_importance=0.90,
            role_relevance=0.82,
            inclusion_reason="both",
            in_for_you=True,
            section_hint="decisions",
        ),
        SelectedFact(
            fact=ExtractedFact(
                id="f2",
                scope="role_deep_scan",
                role_hash="abc123",
                fact_type="discussion_point",
                content="Dług techniczny w CI/CD wymaga refaktoringu.",
                topic_tags=["CI/CD"],
                utterance_codes=["U004"],
            ),
            global_importance=0.50,
            role_relevance=0.91,
            inclusion_reason="role_quota",
            in_for_you=True,
            section_hint="for_you",
        ),
        SelectedFact(
            fact=ExtractedFact(
                id="f3",
                fact_type="action_item",
                content="Przygotować specyfikację API na staging.",
                owner="Marek",
                deadline="piątek",
                topic_tags=["API"],
                utterance_codes=["U002"],
            ),
            global_importance=0.88,
            role_relevance=0.79,
            inclusion_reason="global_quota",
            in_for_you=False,
            section_hint="action_items",
        ),
    ]

    llm.register_handler(
        _SynthesizedMinutesPayload,
        lambda _msgs: _SynthesizedMinutesPayload(
            executive_summary="Ustalono start migracji API na 15.05 oraz plan działań dla dev.",
            for_you=[
                _SynthesizedBullet(
                    fact_ids=["f2"],
                    text="Dług techniczny w module CI/CD wymaga refaktoringu.",
                    fact_type="discussion_point",
                    utterance_codes=["U004"],
                )
            ],
            decisions=[
                _SynthesizedBullet(
                    fact_ids=["f1"],
                    text="Migracja API do mikroserwisów rusza 15.05.",
                    fact_type="decision",
                    utterance_codes=["U001"],
                )
            ],
            action_items=[
                _SynthesizedActionItem(
                    fact_ids=["f3"],
                    text="Marek przygotuje specyfikację API na staging do piątku.",
                    owner="Marek",
                    task="Przygotować specyfikację API na staging",
                    deadline="piątek",
                    utterance_codes=["U002"],
                )
            ],
        ),
    )

    doc = await synthesize_minutes(
        selected,
        meeting_title="Arch Review",
        role=role,
        output_language="auto",
        detected_language="mixed",
        glossary=[GlossaryTerm(id="g1", term="API", expansion="Application Programming Interface")],
        llm=llm,
    )

    assert doc.output_language == "pl"
    assert doc.meeting_title == "Arch Review"
    assert doc.role_name == role.name
    # f2 is deep_scan role_quota discussion_point -> in for_you, NOT duplicated in other_topics!
    fy_deep = [b for b in doc.for_you if b.is_deep_scan]
    assert len(fy_deep) == 1
    assert fy_deep[0].utterance_codes == ["U004"]
    assert fy_deep[0].inclusion_reason == "role_quota"
    assert doc.other_topics == []
    # f1 preserved in decisions (and reconciled into for_you because in_for_you=True)
    assert doc.decisions[0].global_importance == pytest.approx(0.90)
    assert doc.decisions[0].inclusion_reason == "both"
    assert doc.action_items[0].owner == "Marek"
    assert doc.action_items[0].deadline == "piątek"


def test_synthesizer_json_schemas_require_all_properties() -> None:
    for schema_cls in (_SynthesizedBullet, _SynthesizedActionItem, _SynthesizedMinutesPayload):
        schema = schema_cls.model_json_schema()
        props = set(schema["properties"].keys())
        assert set(schema["required"]) == props

    payload_schema = _SynthesizedMinutesPayload.model_json_schema()
    assert {
        "executive_summary",
        "for_you",
        "decisions",
        "action_items",
        "risks_and_questions",
        "other_topics",
    }.issubset(set(payload_schema["required"]))
    bullet_def = payload_schema["$defs"]["_SynthesizedBullet"]
    assert {"fact_ids", "text", "fact_type", "topic_tags", "utterance_codes"}.issubset(
        set(bullet_def["required"])
    )
    action_def = payload_schema["$defs"]["_SynthesizedActionItem"]
    assert {"fact_ids", "utterance_codes", "owner", "task", "deadline"}.issubset(
        set(action_def["required"])
    )


def test_reconcile_rejects_prompt_echo_unmatched_and_backfills_action_fields() -> None:
    role = _dev_role()
    selected = [
        SelectedFact(
            fact=ExtractedFact(
                id="f-dec",
                fact_type="decision",
                content=(
                    "Wdrażamy PgBouncer i indeks złożony na tabeli transactions przed piątkiem."
                ),
                topic_tags=["PgBouncer", "PostgreSQL"],
                utterance_codes=["U006"],
            ),
            global_importance=0.92,
            role_relevance=0.88,
            inclusion_reason="both",
            in_for_you=True,
            section_hint="decisions",
        ),
        SelectedFact(
            fact=ExtractedFact(
                id="f-act",
                fact_type="action_item",
                content=(
                    "Kasia (Sales) wyśle do FinPay zaktualizowany harmonogram rolloutu "
                    "do jutra do 12:00."
                ),
                owner=None,
                deadline=None,
                topic_tags=["FinPay"],
                utterance_codes=["U009"],
            ),
            global_importance=0.86,
            role_relevance=0.60,
            inclusion_reason="global_quota",
            in_for_you=False,
            section_hint="action_items",
        ),
        SelectedFact(
            fact=ExtractedFact(
                id="f-risk",
                fact_type="risk",
                content="Ryzyko braku wsparcia L2 na weekend po wdrożeniu przez urlop Tomka.",
                topic_tags=["on-call", "SRE"],
                utterance_codes=["U008"],
            ),
            global_importance=0.81,
            role_relevance=0.75,
            inclusion_reason="both",
            in_for_you=True,
            section_hint="risks_and_questions",
        ),
        SelectedFact(
            fact=ExtractedFact(
                id="f-metric",
                fact_type="metric",
                content="Wzrost opóźnień bazy PostgreSQL wystąpił przy obciążeniu 800 req/s.",
                topic_tags=["PostgreSQL"],
                utterance_codes=["U002"],
            ),
            global_importance=0.65,
            role_relevance=0.40,
            inclusion_reason="global_quota",
            in_for_you=False,
            section_hint="other_topics",
        ),
    ]

    # Exact prompt-echo garbage observed from qwen3:4b plus an unmatched hallucinated bullet
    bad_payload = _SynthesizedMinutesPayload(
        executive_summary="2-3 concise sentences capturing meeting context and outcomes",
        for_you=[
            _SynthesizedBullet(
                fact_ids=[],
                text="top highlights marked `for_you=true` tailored to the target role",
                utterance_codes=[],
            ),
            _SynthesizedBullet(
                fact_ids=[],
                text="Wymyślony punkt bez dopasowanego faktu i bez kodów wypowiedzi.",
                utterance_codes=[],
            ),
        ],
        decisions=[
            _SynthesizedBullet(
                fact_ids=[],
                text="all decision facts",
                utterance_codes=[],
            ),
            _SynthesizedBullet(
                fact_ids=["f-dec"],
                text="all decision facts",  # Even with valid fact_id, prompt echo MUST be dropped!
                utterance_codes=["U006"],
            ),
        ],
        action_items=[
            _SynthesizedActionItem(
                fact_ids=[],
                text=(
                    "all action_item facts with explicit `owner`, `task`, and `deadline` "
                    "(leave null if not stated in the fact)"
                ),
                owner=None,
                task="",
                deadline=None,
                utterance_codes=[],
            ),
        ],
        risks_and_questions=[
            _SynthesizedBullet(
                fact_ids=[],
                text="all risk and open_question facts",
                utterance_codes=[],
            ),
        ],
        other_topics=[
            _SynthesizedBullet(
                fact_ids=[],
                text="remaining discussion_point / metric facts not already placed in `for_you`",
                utterance_codes=[],
            ),
        ],
    )

    doc = _reconcile_minutes_document(
        bad_payload,
        selected,
        meeting_title="Sync Q3 — Płatności BLIK One-Click (FinPay)",
        role=role,
        output_language="pl",
    )

    all_bullets = [
        *doc.for_you,
        *doc.decisions,
        *doc.action_items,
        *doc.risks_and_questions,
        *doc.other_topics,
    ]
    assert all(b.utterance_codes for b in all_bullets)
    assert all(not _is_prompt_echo_or_placeholder(b.text, "pl") for b in all_bullets)
    assert "Wymyślony punkt" not in " ".join(b.text for b in all_bullets)

    # Prompt-echo executive summary replaced with grounded Polish summary mentioning actual facts
    assert "concise sentences" not in doc.executive_summary.lower()
    assert "PgBouncer" in doc.executive_summary
    assert "Sync Q3" in doc.executive_summary

    # Action item fallback populated owner and deadline cleanly
    assert len(doc.action_items) == 1
    assert doc.action_items[0].owner == "Kasia (Sales)"
    assert doc.action_items[0].deadline == "do jutra do 12:00"
    assert doc.action_items[0].utterance_codes == ["U009"]

    # English boilerplate summary is also rejected in Polish mode
    en_boilerplate_payload = _SynthesizedMinutesPayload(
        executive_summary=(
            "This meeting summary covers all key decisions and action items from the discussion."
        )
    )
    doc_pl = _reconcile_minutes_document(
        en_boilerplate_payload,
        selected,
        meeting_title="Sync Q3",
        role=role,
        output_language="pl",
    )
    assert "This meeting summary" not in doc_pl.executive_summary
    assert "PgBouncer" in doc_pl.executive_summary

    # English mode replaces prompt-echo summary with grounded English summary
    doc_en = _reconcile_minutes_document(
        bad_payload,
        selected,
        meeting_title="Q3 Sync",
        role=role,
        output_language="en",
    )
    assert "concise sentences" not in doc_en.executive_summary.lower()
    assert "During 'Q3 Sync'" in doc_en.executive_summary


async def test_synthesize_minutes_recovers_gracefully_on_validation_error() -> None:
    from backend.app.llm.client import LLMValidationError

    role = RoleProfile(
        id="preset-em",
        name="Engineering Manager",
        focus_topics=["architektura", "wydajność"],
        deprioritize=["marketing"],
        always_include=["decision", "action_item", "risk"],
        detail_level="medium",
        max_bullets=14,
    )
    selected = [
        SelectedFact(
            fact=ExtractedFact(
                id="f-dec",
                fact_type="decision",
                content="Zatwierdzono wdrożenie PgBouncer do końca października.",
                topic_tags=["architektura"],
                utterance_codes=["U001"],
                base_global_importance=0.92,
            ),
            global_importance=0.92,
            role_relevance=0.88,
            inclusion_reason="both",
            in_for_you=True,
            section_hint="decisions",
        )
    ]

    def _raise_validation(_msgs: list[dict[str, str]]) -> _SynthesizedMinutesPayload:
        raise LLMValidationError("simulated truncated JSON")

    llm = MockLLMClient()
    llm.register_handler(_SynthesizedMinutesPayload, _raise_validation)

    doc = await synthesize_minutes(
        selected_facts=selected,
        meeting_title="PayFlow Q3/Q4",
        role=role,
        output_language="pl",
        detected_language="pl",
        glossary=[],
        llm=llm,
    )
    assert "PgBouncer" in doc.executive_summary
    assert len(doc.for_you) == 1
    assert len(doc.decisions) == 1
    assert doc.decisions[0].utterance_codes == ["U001"]


# ---------------------------------------------------------------------------
# Stage 8: 2-Stage Verifier tests
# ---------------------------------------------------------------------------


async def test_verifier_stage1_stage2_and_strict_mode() -> None:
    utts = _sample_utterances()
    draft = MinutesDocument(
        meeting_title="Test Sync",
        role_name="Product Manager",
        output_language="pl",
        executive_summary="Krótkie podsumowanie.",
        decisions=[
            BulletItem(
                id="b-ok",
                text="Migracja API rusza 15.05.",
                fact_type="decision",
                utterance_codes=["U001"],
            ),
            BulletItem(
                id="b-bad-num",
                text="Migracja API kosztuje 999999 PLN i rusza 15.05.",
                fact_type="decision",
                utterance_codes=["U001"],
            ),
            BulletItem(
                id="b-no-cite",
                text="Wymyślona decyzja bez cytowań.",
                fact_type="decision",
                utterance_codes=["U999"],  # Invalid code!
            ),
        ],
        action_items=[
            ActionItem(
                id="a-bad-owner",
                text="Przygotować plan deploymentu do piątku.",
                owner="Zygmunt",  # Not in U002 (Marek)!
                task="Przygotować plan deploymentu",
                deadline="piątek",
                utterance_codes=["U002"],
            )
        ],
    )

    # Stage 1 deterministic only
    s1_doc, s1_metrics = ground_and_verify_deterministic(draft, utts, strict_verification=False)
    dec_by_id = {b.id: b for b in s1_doc.decisions}
    assert dec_by_id["b-ok"].verification_status == "supported"
    assert len(dec_by_id["b-ok"].source_spans) == 1
    assert dec_by_id["b-ok"].source_spans[0].speaker == "Anna"
    assert dec_by_id["b-ok"].source_spans[0].start_char == utts[0].start_char
    assert dec_by_id["b-bad-num"].verification_status == "partial"
    assert "999999" in (dec_by_id["b-bad-num"].verification_note or "")
    assert dec_by_id["b-no-cite"].verification_status == "unsupported"
    assert dec_by_id["b-no-cite"].source_spans == []
    assert s1_doc.action_items[0].verification_status == "partial"
    assert "Zygmunt" in (s1_doc.action_items[0].verification_note or "")
    assert s1_metrics["invalid_citations_removed"] == 1
    assert s1_metrics["unsupported_count"] == 1

    # Stage 2 LLM faithfulness verifier downgrading b-bad-num to unsupported
    llm = MockLLMClient()
    llm.register_handler(
        _BatchVerificationResult,
        lambda _msgs: _BatchVerificationResult(
            judgments=[
                _BulletJudgment(bullet_id="b-ok", status="supported", note="Matches U001."),
                _BulletJudgment(
                    bullet_id="b-bad-num",
                    status="unsupported",
                    note="Cost 999999 PLN is fabricated.",
                ),
            ]
        ),
    )

    # Non-strict mode: keeps unsupported bullets with warning status & note
    non_strict_cfg = PipelineConfig(enable_llm_verification=True, strict_verification=False)
    flagged_doc, flagged_metrics = await verify_minutes_document(
        draft, utts, non_strict_cfg, llm
    )
    flagged_dec = {b.id: b for b in flagged_doc.decisions}
    assert flagged_dec["b-bad-num"].verification_status == "unsupported"
    assert flagged_dec["b-no-cite"].verification_status == "unsupported"
    assert flagged_metrics["dropped_unsupported_count"] == 0
    assert flagged_metrics["unsupported_count"] == 2

    # Strict mode: drops both unsupported bullets and reports dropped_unsupported_count == 2
    strict_cfg = PipelineConfig(enable_llm_verification=True, strict_verification=True)
    strict_doc, strict_metrics = await verify_minutes_document(draft, utts, strict_cfg, llm)
    assert [b.id for b in strict_doc.decisions] == ["b-ok"]
    assert strict_metrics["dropped_unsupported_count"] == 2
    assert strict_metrics["unsupported_count"] == 0


async def test_verifier_stage2_prompt_includes_open_question_rule() -> None:
    utts = _sample_utterances()
    draft = MinutesDocument(
        meeting_title="Test Sync",
        role_name="Engineering Manager",
        output_language="pl",
        executive_summary="Krótkie podsumowanie.",
        risks_and_questions=[
            BulletItem(
                id="q-1",
                text="Czy mamy potwierdzone terminy wydań w Q3 dla klienta?",
                fact_type="open_question",
                utterance_codes=["U003"],
            ),
            BulletItem(
                id="r-1",
                text="Ryzyko przekroczenia budżetu 50000 PLN.",
                fact_type="risk",
                utterance_codes=["U003"],
            ),
        ],
    )

    captured_messages: list[list[dict[str, str]]] = []

    def _capture_and_judge(msgs: list[dict[str, str]]) -> _BatchVerificationResult:
        captured_messages.append(msgs)
        return _BatchVerificationResult(
            judgments=[
                _BulletJudgment(bullet_id="q-1", status="supported", note=""),
                _BulletJudgment(bullet_id="r-1", status="supported", note=""),
            ]
        )

    llm = MockLLMClient()
    llm.register_handler(_BatchVerificationResult, _capture_and_judge)

    cfg = PipelineConfig(enable_llm_verification=True, strict_verification=False)
    verified_doc, metrics = await verify_minutes_document(draft, utts, cfg, llm)

    assert len(captured_messages) == 1
    system_prompt = captured_messages[0][0]["content"]
    user_prompt = captured_messages[0][1]["content"]

    assert "open_question" in system_prompt
    assert "does NOT need to contain an answer or resolution" in system_prompt
    assert "SAME language as the bullet" in system_prompt
    assert "Leave `note` empty when `status` is `supported`" in system_prompt
    assert "type=open_question" in user_prompt
    assert "type=risk" in user_prompt

    by_id = {b.id: b for b in verified_doc.risks_and_questions}
    assert by_id["q-1"].verification_status == "supported"
    assert by_id["q-1"].verification_note is None
    assert by_id["r-1"].verification_status == "supported"
    assert by_id["r-1"].verification_note is None
    assert metrics["supported_count"] == 2
    assert metrics["partial_count"] == 0


# ---------------------------------------------------------------------------
# End-to-End Orchestrator tests (Cache, Deep Scan, Baseline, Compare)
# ---------------------------------------------------------------------------


def _register_deterministic_extraction(llm: MockLLMClient) -> None:
    """Register rich deterministic extraction responses distinguishing Map vs Deep Scan."""

    def _handle_extract(messages: list[dict[str, str]]) -> ChunkExtractionResponse:
        sys_msg = messages[0].get("content", "")
        if "Role Deep Scan" in sys_msg:
            return ChunkExtractionResponse(
                facts=[
                    RawExtractedFact(
                        fact_type="discussion_point",
                        content="Subtelny dług techniczny w pipeline CI/CD opóźnia release.",
                        topic_tags=["CI/CD", "dług techniczny", "deployment"],
                        utterance_codes=["U004"],
                        quote="Dług techniczny w module CI/CD spowalnia testy",
                        base_global_importance=0.55,
                    )
                ]
            )
        return ChunkExtractionResponse(
            facts=[
                RawExtractedFact(
                    fact_type="decision",
                    content="Migracja API do mikroserwisów rusza 15.05.",
                    topic_tags=["API", "architektura"],
                    utterance_codes=["U001"],
                    quote="migracja API do nowej architektury mikroserwisów rusza 15.05",
                    base_global_importance=0.92,
                ),
                RawExtractedFact(
                    fact_type="action_item",
                    content="Przygotować specyfikację API i plan deploymentu na staging.",
                    owner="Marek",
                    deadline="piątek",
                    topic_tags=["API", "deployment"],
                    utterance_codes=["U002"],
                    quote="Przygotuję specyfikację API oraz plan deploymentu",
                    base_global_importance=0.86,
                ),
                RawExtractedFact(
                    fact_type="risk",
                    content="Ryzyko przekroczenia budżetu 50000 PLN i terminy wydań w Q3.",
                    topic_tags=["budżet", "terminy wydań"],
                    utterance_codes=["U003"],
                    quote="ryzyko przekroczenia budżetu 50000 PLN",
                    base_global_importance=0.82,
                ),
                RawExtractedFact(
                    fact_type="decision",
                    content="Priorytetem roadmapy jest feedback klientów i stabilizacja v2.",
                    topic_tags=["roadmapa", "priorytety", "feedback klientów"],
                    utterance_codes=["U005"],
                    quote="priorytetem roadmapy jest feedback klientów",
                    base_global_importance=0.88,
                ),
            ]
        )

    llm.register_handler(ChunkExtractionResponse, _handle_extract)


async def test_orchestrator_end_to_end_cache_hit_and_compare(tmp_path: Path) -> None:
    db_path = tmp_path / "orch.db"
    settings = Settings(db_path=db_path)
    db = Database(db_path)
    db.init_db(seed_presets=True)

    meetings_repo = MeetingRepository(db)
    meeting = meetings_repo.create_meeting(
        title="Product & Arch Sync",
        parsed=_sample_parsed_transcript(),
        source_filename="sync.txt",
    )

    llm = MockLLMClient()
    _register_deterministic_extraction(llm)
    orchestrator = PipelineOrchestrator(db=db, llm=llm, settings=settings)

    # Run 1: Product Manager (cache MISS -> full Map-Reduce)
    events_run1: list[ProgressEvent] = []

    async def _collect_r1(ev: ProgressEvent) -> None:
        events_run1.append(ev)

    cfg_pm = PipelineConfig(
        model_profile="fast_4gb",
        output_language="auto",
        enable_deep_scan=False,
        enable_llm_verification=True,
        enable_llm_scoring=False,
        enable_embeddings=True,
    )
    run_pm = await orchestrator.run_meeting_minutes(
        meeting.id, "preset-pm", cfg_pm, on_progress=_collect_r1
    )

    stages_r1 = [e.stage for e in events_run1]
    assert "parsing" in stages_r1
    assert "chunking" in stages_r1
    assert "extracting" in stages_r1
    assert "reducing" in stages_r1
    assert "scoring" in stages_r1
    assert "synthesizing" in stages_r1
    assert "verifying" in stages_r1
    assert stages_r1[-1] == "completed"
    assert events_run1[-1].run_id == run_pm.id

    assert run_pm.metrics["cache_hit"] is False
    assert run_pm.metrics["grounding_rate"] == pytest.approx(1.0)
    assert isinstance(run_pm.metrics["total_seconds"], float)
    assert run_pm.metrics["chunks_count"] == run_pm.metrics["chunk_count"] >= 1
    assert run_pm.metrics["facts_extracted"] >= run_pm.metrics["facts_after_dedup"] >= 1
    assert run_pm.metrics["facts_after_dedup"] == run_pm.metrics["base_facts_count"]
    assert len(run_pm.generated_minutes.decisions) >= 2
    assert len(run_pm.generated_minutes.action_items) >= 1
    assert all(b.source_spans for b in run_pm.generated_minutes.decisions)

    # Record ChunkExtractionResponse calls before Run 2
    extract_calls_after_r1 = sum(
        1 for entry in llm.call_log if entry.get("schema") == "ChunkExtractionResponse"
    )
    assert extract_calls_after_r1 >= 1

    # Run 2: Switch role to Software Developer -> SQLite cache HIT (skips Map-Reduce!)
    events_run2: list[ProgressEvent] = []

    async def _collect_r2(ev: ProgressEvent) -> None:
        events_run2.append(ev)

    run_dev = await orchestrator.run_meeting_minutes(
        meeting.id, "preset-dev", cfg_pm, on_progress=_collect_r2
    )
    stages_r2 = [e.stage for e in events_run2]
    assert "cache" in stages_r2
    assert "chunking" not in stages_r2
    assert "extracting" not in stages_r2
    assert "reducing" not in stages_r2
    assert run_dev.metrics["cache_hit"] is True

    extract_calls_after_r2 = sum(
        1 for entry in llm.call_log if entry.get("schema") == "ChunkExtractionResponse"
    )
    assert extract_calls_after_r2 == extract_calls_after_r1

    # Compare the two runs
    comparison = orchestrator.compare_runs(run_pm, run_dev)
    assert comparison.run_a.id == run_pm.id
    assert comparison.run_b.id == run_dev.id
    assert "U001" in comparison.shared_utterance_codes
    assert "U002" in comparison.shared_utterance_codes

    # Force re-extract bypasses cache
    cfg_force = cfg_pm.model_copy(update={"force_reextract": True})
    run_forced = await orchestrator.run_meeting_minutes(meeting.id, "preset-dev", cfg_force)
    assert run_forced.metrics["cache_hit"] is False
    extract_calls_after_force = sum(
        1 for entry in llm.call_log if entry.get("schema") == "ChunkExtractionResponse"
    )
    assert extract_calls_after_force > extract_calls_after_r2


async def test_orchestrator_role_deep_scan_cache_and_baseline_mode(tmp_path: Path) -> None:
    db_path = tmp_path / "deep_base.db"
    settings = Settings(db_path=db_path)
    db = Database(db_path)
    db.init_db(seed_presets=True)

    meeting = MeetingRepository(db).create_meeting(
        title="Deep Scan & Baseline Meeting",
        parsed=_sample_parsed_transcript(),
    )
    assert RoleRepository(db).get_role("preset-dev") is not None

    llm = MockLLMClient()
    _register_deterministic_extraction(llm)
    orchestrator = PipelineOrchestrator(db=db, llm=llm, settings=settings)

    # 1) Deep Scan enabled -> first run misses deep_scan cache, second run hits it
    cfg_ds = PipelineConfig(
        enable_deep_scan=True,
        enable_llm_scoring=False,
        enable_llm_verification=False,
    )
    run_ds_1 = await orchestrator.run_meeting_minutes(meeting.id, "preset-dev", cfg_ds)
    assert run_ds_1.metrics["deep_scan_enabled"] is True
    assert run_ds_1.metrics["deep_scan_cache_hit"] is False
    assert run_ds_1.metrics["deep_scan_facts_count"] == 1
    assert any(
        b.is_deep_scan
        for b in (
            *run_ds_1.generated_minutes.for_you,
            *run_ds_1.generated_minutes.other_topics,
        )
    )

    extract_calls_after_ds1 = sum(
        1 for entry in llm.call_log if entry.get("schema") == "ChunkExtractionResponse"
    )

    run_ds_2 = await orchestrator.run_meeting_minutes(meeting.id, "preset-dev", cfg_ds)
    assert run_ds_2.metrics["cache_hit"] is True
    assert run_ds_2.metrics["deep_scan_cache_hit"] is True
    assert run_ds_2.metrics["deep_scan_facts_count"] == 1
    extract_calls_after_ds2 = sum(
        1 for entry in llm.call_log if entry.get("schema") == "ChunkExtractionResponse"
    )
    assert extract_calls_after_ds2 == extract_calls_after_ds1

    # 2) Baseline mode -> single prompt + deterministic span grounding
    cfg_base = PipelineConfig(mode="baseline", output_language="pl")
    run_base = await orchestrator.run_meeting_minutes(meeting.id, "preset-pm", cfg_base)
    assert run_base.metrics["mode"] == "baseline"
    assert isinstance(run_base.metrics["total_seconds"], float)
    assert run_base.metrics["chunks_count"] == 0
    assert run_base.generated_minutes.meeting_title == meeting.title
    assert run_base.generated_minutes.role_name == "Product Manager"
    assert run_base.generated_minutes.output_language == "pl"
    assert run_base.metrics["grounding_rate"] == pytest.approx(1.0)
    assert all(b.source_spans for b in run_base.generated_minutes.decisions)


def test_compare_runs_detects_role_unique_bullets(tmp_path: Path) -> None:
    db_path = tmp_path / "cmp.db"
    db = Database(db_path)
    db.init_db(seed_presets=True)
    meeting = MeetingRepository(db).create_meeting(
        title="Compare Meeting",
        parsed=_sample_parsed_transcript(),
    )
    orchestrator = PipelineOrchestrator(
        db=db,
        llm=MockLLMClient(),
        settings=Settings(db_path=db_path),
    )

    doc_a = MinutesDocument(
        meeting_title="Compare Meeting",
        role_name="Product Manager",
        output_language="pl",
        executive_summary="PM summary",
        for_you=[
            BulletItem(
                id="pm-only",
                text="Feedback klientów w v2.",
                fact_type="discussion_point",
                utterance_codes=["U005"],
            )
        ],
        decisions=[
            BulletItem(
                id="shared-dec",
                text="Migracja API rusza 15.05.",
                fact_type="decision",
                utterance_codes=["U001"],
            )
        ],
    )
    doc_b = MinutesDocument(
        meeting_title="Compare Meeting",
        role_name="Software Developer",
        output_language="pl",
        executive_summary="Dev summary",
        for_you=[
            BulletItem(
                id="dev-only",
                text="Dług techniczny w CI/CD.",
                fact_type="discussion_point",
                utterance_codes=["U004"],
            )
        ],
        decisions=[
            BulletItem(
                id="shared-dec-b",
                text="Migracja API rusza 15.05.",
                fact_type="decision",
                utterance_codes=["U001"],
            )
        ],
    )

    run_a = orchestrator.runs.create_run(
        meeting_id=meeting.id,
        role_profile_id="preset-pm",
        role_name="Product Manager",
        config=PipelineConfig(),
        generated_minutes=doc_a,
    )
    run_b = orchestrator.runs.create_run(
        meeting_id=meeting.id,
        role_profile_id="preset-dev",
        role_name="Software Developer",
        config=PipelineConfig(),
        generated_minutes=doc_b,
    )

    cmp_res = orchestrator.compare_runs(run_a, run_b)
    assert cmp_res.shared_utterance_codes == ["U001"]
    assert [b.id for b in cmp_res.only_a_bullets] == ["pm-only"]
    assert [b.id for b in cmp_res.only_b_bullets] == ["dev-only"]
