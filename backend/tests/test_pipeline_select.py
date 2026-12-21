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
    _ROLE_SCORE_BATCH_SIZE,
    ScoredFact,
    _BatchRoleScoreResult,
    _FactRoleScoreItem,
    compute_heuristic_global_importance,
    score_facts,
)
from backend.app.pipeline.selector import SelectedFact, select_facts_with_quotas
from backend.app.pipeline.synthesizer import (
    _derive_action_task,
    _FastExecutiveSummary,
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
    _content_overlap_score,
    _number_appears_in_source,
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

    # 3) Embeddings ON + LLM scoring ON with deterministic handler (1-based ordinal idx)
    llm_hybrid = MockLLMClient()
    llm_hybrid.register_handler(
        _BatchRoleScoreResult,
        lambda _msgs: _BatchRoleScoreResult(
            scores=[
                _FactRoleScoreItem(idx=1, role_relevance=0.95),
                _FactRoleScoreItem(idx=2, role_relevance=0.10),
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


async def test_score_facts_bge_m3_anisotropy_calibration() -> None:
    """Calibrated bge-m3 scoring separates focus vs unrelated vs deprioritized without LLM."""
    import math

    settings = Settings(deprioritize_lambda=0.35, role_threshold=0.55)
    role = RoleProfile(
        id="preset-em",
        name="Engineering Manager",
        focus_topics=["architektura"],
        deprioritize=["marketing"],
        always_include=["decision", "action_item", "risk"],
        detail_level="medium",
        max_bullets=10,
    )

    # Construct 3D unit vectors with controlled exact cosines mimicking bge-m3 anisotropy
    # (unrelated Polish pairs sit at ~0.44-0.46 cosine instead of ~0.0).
    def _vec_with_cosines(c_focus: float, c_deprio: float) -> list[float]:
        # focus = [1, 0, 0], deprio = [0.44, sqrt(1 - 0.44^2), 0]
        d0 = 0.44
        d1 = math.sqrt(1.0 - d0 * d0)
        x = c_focus
        y = (c_deprio - x * d0) / d1
        z_sq = max(0.0, 1.0 - x * x - y * y)
        return [x, y, math.sqrt(z_sq)]

    focus_vec = [1.0, 0.0, 0.0]
    deprio_vec = [0.44, math.sqrt(1.0 - 0.44 * 0.44), 0.0]

    class _ControlledEmbedClient(MockLLMClient):
        async def embed_batch(
            self,
            texts: list[str],
            *,
            model: str | None = None,
        ) -> list[list[float]]:
            self.embed_calls += 1
            out: list[list[float]] = []
            for text in texts:
                if "architektura" in text.lower():
                    out.append(focus_vec)
                elif "marketing" in text.lower():
                    out.append(deprio_vec)
                else:
                    out.append(_vec_with_cosines(0.44, 0.44))
            return out

    facts = [
        ExtractedFact(
            id="f-focus-top",
            fact_type="discussion_point",
            content="Nowa architektura mikroserwisów zmniejszy opóźnienia.",
            utterance_codes=["U001"],
            base_global_importance=0.55,
        ),
        ExtractedFact(
            id="f-focus-em",
            fact_type="discussion_point",
            content="Wdrożenie PgBouncer i repliki bazy przed weekendem.",
            utterance_codes=["U002"],
            base_global_importance=0.50,
        ),
        ExtractedFact(
            id="f-unrelated",
            fact_type="discussion_point",
            content="Omówiono harmonogram urlopów administracji biura.",
            utterance_codes=["U003"],
            base_global_importance=0.45,
        ),
        ExtractedFact(
            id="f-deprio",
            fact_type="discussion_point",
            content="Kampania w mediach społecznościowych dla nowego produktu.",
            utterance_codes=["U004"],
            base_global_importance=0.45,
        ),
    ]
    # Live PayFlow bge-m3 EM range: top EM facts sit at ~0.43-0.46, low unrelated at ~0.35.
    fact_embeddings = {
        "f-focus-top": _vec_with_cosines(0.46, 0.42),
        "f-focus-em": _vec_with_cosines(0.44, 0.42),
        "f-unrelated": _vec_with_cosines(0.35, 0.40),
        "f-deprio": _vec_with_cosines(0.40, 0.68),
    }

    llm = _ControlledEmbedClient()
    scored = await score_facts(
        facts,
        role,
        settings,
        llm,
        fact_embeddings=fact_embeddings,
        enable_embeddings=True,
        enable_llm_scoring=False,
    )
    by_id = {sf.fact.id: sf for sf in scored}

    # Both EM-relevant facts cross role_threshold=0.55 even at realistic 0.44-0.46 cosine!
    assert by_id["f-focus-top"].role_relevance >= 0.70
    assert by_id["f-focus-em"].role_relevance >= 0.55
    # Low-cosine unrelated fact (<0.38) stays well below role_threshold=0.55
    assert by_id["f-unrelated"].role_relevance <= 0.25
    # Deprioritized fact is strongly suppressed by excess deprioritize penalty
    assert by_id["f-deprio"].role_relevance <= 0.15
    assert (
        by_id["f-focus-top"].role_relevance
        > by_id["f-focus-em"].role_relevance
        > by_id["f-unrelated"].role_relevance
        > by_id["f-deprio"].role_relevance
    )

    # Confirm selector surfaces top EM facts into for_you without needing LLM scoring
    selected = select_facts_with_quotas(scored, role, role_threshold=settings.role_threshold)
    for_you_ids = {sf.fact.id for sf in selected if sf.in_for_you}
    assert "f-focus-top" in for_you_ids
    assert "f-focus-em" in for_you_ids
    assert "f-unrelated" not in for_you_ids
    assert "f-deprio" not in for_you_ids


async def test_score_facts_llm_ordinal_idx_single_batch_and_num_gpu() -> None:
    assert _ROLE_SCORE_BATCH_SIZE == 40
    settings = Settings(w_emb=0.0, w_llm_role=1.0)
    role = _pm_role()
    facts = [
        ExtractedFact(
            id=f"fact-c0-{i:02d}-a1b2c3d4",
            fact_type="discussion_point",
            content=f"Punkt dyskusji numer {i}.",
            utterance_codes=["U001"],
        )
        for i in range(1, 36)  # 35 facts -> single LLM call at batch size 40
    ]

    llm = MockLLMClient()
    llm.register_handler(
        _BatchRoleScoreResult,
        lambda _msgs: _BatchRoleScoreResult(
            scores=[
                _FactRoleScoreItem(idx=1, role_relevance=1.0),
                _FactRoleScoreItem(idx=35, role_relevance=0.20),
            ]
        ),
    )

    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        _FactRoleScoreItem(idx=1, role_relevance=1.25)

    item_schema = _FactRoleScoreItem.model_json_schema()
    assert set(item_schema["required"]) == {"idx", "role_relevance"}
    assert item_schema["properties"]["role_relevance"]["minimum"] == 0.0
    assert item_schema["properties"]["role_relevance"]["maximum"] == 1.0

    scored = await score_facts(
        facts,
        role,
        settings,
        llm,
        enable_embeddings=False,
        enable_llm_scoring=True,
        num_gpu=99,
    )
    assert llm.chat_json_calls == 1
    assert llm.call_log[0]["num_gpu"] == 99
    by_id = {sf.fact.id: sf for sf in scored}
    assert by_id[facts[0].id].llm_role == pytest.approx(1.0)
    assert by_id[facts[-1].id].llm_role == pytest.approx(0.20)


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


def test_quota_selection_tier1_overflow_never_starves_role_quota_or_other_topics() -> None:
    exec_role = RoleProfile(
        id="preset-exec",
        name="Zarząd / Executive",
        is_preset=True,
        focus_topics=[
            "cele strategiczne",
            "budżet i ROI",
            "kluczowe ryzyka biznesowe",
            "główne kamienie milowe",
        ],
        deprioritize=["szczegóły techniczne", "operacyjne detale zadań"],
        always_include=["decision", "risk"],
        detail_level="low",
        max_bullets=10,
    )

    def _mk(
        fid: str,
        ftype: Any,
        content: str,
        g: float,
        r: float,
        *,
        focus_sim: float = 0.45,
        deprio_sim: float = 0.35,
    ) -> ScoredFact:
        return ScoredFact(
            fact=ExtractedFact(
                id=fid,
                fact_type=ftype,
                content=content,
                utterance_codes=["U001"],
                base_global_importance=g,
            ),
            global_importance=g,
            role_relevance=r,
            heuristic_global=g,
            llm_global=g,
            embedding_role=r,
            max_focus_sim=focus_sim,
            max_deprioritize_sim=deprio_sim,
        )

    # 12 Tier-1 global facts exceeding max_bullets=10 (simulating rich 30-min meeting overflow!)
    scored: list[ScoredFact] = [
        _mk(f"dec-{i}", "decision", f"Decyzja operacyjna #{i}.", 0.86, 0.38)
        for i in range(1, 11)
    ]
    # Generic dev micro-ops risk that matches Executive deprioritize
    scored.append(
        _mk(
            "risk-micro-ops",
            "risk",
            "Operacyjne detale zadań i dostępność laptopa dewelopera w niedzielę.",
            0.78,
            0.64,
            focus_sim=0.40,
            deprio_sim=0.62,
        )
    )
    # Strategic decision that genuinely matches Executive
    scored.append(
        _mk(
            "dec-strategic",
            "decision",
            "Zatwierdzono budżet i ROI dla migracji RDS $1100 miesięcznie.",
            0.93,
            0.84,
            focus_sim=0.58,
            deprio_sim=0.30,
        )
    )
    # High-relevance non-Tier-1 metrics for Executive (must NOT be starved by 12 Tier-1 facts!)
    scored.extend(
        [
            _mk(
                "metric-mrr",
                "metric",
                "MRR wzrósł o 18% kwartalnie przy kontrakcie NovaMart 320 tys. PLN.",
                0.76,
                0.89,
                focus_sim=0.60,
                deprio_sim=0.28,
            ),
            _mk(
                "metric-salary",
                "metric",
                "Widełki płacowe wzrosły o 10-12% w budżecie rekrutacyjnym Q4.",
                0.71,
                0.79,
                focus_sim=0.55,
                deprio_sim=0.31,
            ),
            _mk(
                "metric-churn",
                "metric",
                "Churn klientów spadł do 2.1% w Q3.",
                0.68,
                0.74,
                focus_sim=0.52,
                deprio_sim=0.32,
            ),
            # Additional high-importance metrics/topics for Pozostałe tematy reserve
            _mk(
                "oth-ux",
                "metric",
                "42% użytkowników odpada na kroku 3 onboardingu.",
                0.66,
                0.41,
                focus_sim=0.41,
                deprio_sim=0.39,
            ),
            _mk(
                "oth-csv",
                "metric",
                "Support odnotował 47 zgłoszeń dotyczących eksportu CSV.",
                0.62,
                0.35,
                focus_sim=0.38,
                deprio_sim=0.40,
            ),
            _mk(
                "oth-k8s",
                "discussion_point",
                "Zespół omówił stabilność klastra produkcyjnego przy 850 req/s.",
                0.60,
                0.33,
                focus_sim=0.37,
                deprio_sim=0.42,
            ),
        ]
    )

    selected = select_facts_with_quotas(
        scored,
        exec_role,
        global_threshold=0.72,
        role_threshold=0.55,
    )
    sel_map = {s.fact.id: s for s in selected}
    for_you = [s for s in selected if s.in_for_you]
    other_topics = [
        s
        for s in selected
        if s.fact.fact_type in ("metric", "discussion_point") and not s.in_for_you
    ]

    # Dedicated Role Quota pulled in Executive metrics despite 12 Tier-1 facts > max_bullets=10!
    assert "metric-mrr" in sel_map
    assert "metric-salary" in sel_map
    assert sel_map["metric-mrr"].in_for_you is True
    assert sel_map["metric-salary"].in_for_you is True
    assert sel_map["dec-strategic"].inclusion_reason == "both"
    assert sel_map["dec-strategic"].in_for_you is True

    # Deprioritized micro-ops risk MUST NOT appear in Executive Tier 1 OR Dla Ciebie!
    assert "risk-micro-ops" not in sel_map

    # `for_you` is strictly sorted by role_relevance descending
    fy_scores = [s.role_relevance for s in for_you]
    assert fy_scores == sorted(fy_scores, reverse=True)

    # `other_topics` reserve populated 3 high-importance non-for_you metrics/topics!
    assert len(other_topics) >= 3
    assert {"oth-ux", "oth-csv", "oth-k8s"}.issubset({s.fact.id for s in other_topics})


def test_quota_selection_sales_surfaces_client_risks_when_risk_not_in_always_include() -> None:
    sales_role = RoleProfile(
        id="preset-sales",
        name="Sprzedaż / Account Manager",
        is_preset=True,
        focus_topics=["wymagania klienta", "budżet", "ustalenia kontraktowe"],
        deprioritize=["wewnętrzny refactoring", "dług techniczny"],
        always_include=["decision", "action_item"],
        detail_level="medium",
        max_bullets=12,
    )
    scored = [
        ScoredFact(
            fact=ExtractedFact(
                id="dec-1",
                fact_type="decision",
                content="Wypuśczenie BLIK One-Click na 25 października.",
                utterance_codes=["U036"],
                base_global_importance=0.92,
            ),
            global_importance=0.92,
            role_relevance=0.72,
            heuristic_global=0.85,
            llm_global=0.95,
            embedding_role=0.72,
        ),
        ScoredFact(
            fact=ExtractedFact(
                id="metric-mrr",
                fact_type="metric",
                content="MRR wzrósł o 18% i aneks NovaMart 320 tys. PLN.",
                utterance_codes=["U004"],
                base_global_importance=0.85,
            ),
            global_importance=0.85,
            role_relevance=0.91,
            heuristic_global=0.65,
            llm_global=0.85,
            embedding_role=0.91,
        ),
        ScoredFact(
            fact=ExtractedFact(
                id="risk-czech",
                fact_type="risk",
                content="Brak potwierdzenia formatu faktur dla Czech dla klienta NovaMart.",
                utterance_codes=["U023"],
                base_global_importance=0.86,
            ),
            global_importance=0.82,
            role_relevance=0.52,
            heuristic_global=0.78,
            llm_global=0.86,
            embedding_role=0.52,
            max_focus_sim=0.50,
            max_deprioritize_sim=0.32,
        ),
        ScoredFact(
            fact=ExtractedFact(
                id="risk-tech",
                fact_type="risk",
                content="Wewnętrzny refactoring i dług techniczny bazy danych.",
                utterance_codes=["U009"],
                base_global_importance=0.80,
            ),
            global_importance=0.79,
            role_relevance=0.22,
            heuristic_global=0.78,
            llm_global=0.80,
            embedding_role=0.22,
            max_focus_sim=0.34,
            max_deprioritize_sim=0.65,
        ),
    ]

    selected = select_facts_with_quotas(scored, sales_role, role_threshold=0.55)
    sel_ids = {s.fact.id for s in selected}
    assert "risk-czech" in sel_ids
    assert "risk-tech" not in sel_ids


def test_quota_selection_role_fallback_threshold_when_none_exceed_role_threshold() -> None:
    role = _pm_role().model_copy(update={"max_bullets": 10})
    scored = [
        ScoredFact(
            fact=ExtractedFact(
                id="d1",
                fact_type="decision",
                content="Decyzja o harmonogramie wydania.",
                utterance_codes=["U001"],
                base_global_importance=0.90,
            ),
            global_importance=0.90,
            role_relevance=0.45,
            heuristic_global=0.85,
            llm_global=0.95,
            embedding_role=0.45,
        ),
        ScoredFact(
            fact=ExtractedFact(
                id="m-fallback",
                fact_type="metric",
                content="42% użytkowników porzuca formularz onboardingu.",
                utterance_codes=["U002"],
                base_global_importance=0.65,
            ),
            global_importance=0.65,
            role_relevance=0.48,  # Below 0.55, above 0.42 fallback!
            heuristic_global=0.65,
            llm_global=0.65,
            embedding_role=0.48,
            max_focus_sim=0.46,
            max_deprioritize_sim=0.30,
        ),
        ScoredFact(
            fact=ExtractedFact(
                id="m-too-low",
                fact_type="discussion_point",
                content="Drobna uwaga organizacyjna.",
                utterance_codes=["U003"],
                base_global_importance=0.40,
            ),
            global_importance=0.40,
            role_relevance=0.25,  # Below 0.42 -> excluded from for_you
            heuristic_global=0.40,
            llm_global=0.40,
            embedding_role=0.25,
        ),
    ]

    selected = select_facts_with_quotas(scored, role, role_threshold=0.55)
    sel_map = {s.fact.id: s for s in selected}
    assert sel_map["m-fallback"].inclusion_reason == "role_quota"
    assert sel_map["m-fallback"].in_for_you is True
    assert sel_map["m-too-low"].in_for_you is False


def test_quota_selection_exec_and_sales_filter_low_level_tech_while_keeping_business_risks() -> (
    None
):
    from backend.app.db.seed import PRESET_ROLES

    exec_role = next(r for r in PRESET_ROLES if r.id == "preset-exec")
    sales_role = next(r for r in PRESET_ROLES if r.id == "preset-sales")

    def _mk(
        fid: str,
        ftype: Any,
        content: str,
        g: float,
        r: float,
        *,
        focus_sim: float,
        deprio_sim: float,
    ) -> ScoredFact:
        return ScoredFact(
            fact=ExtractedFact(
                id=fid,
                fact_type=ftype,
                content=content,
                utterance_codes=["U019"],
                base_global_importance=g,
            ),
            global_importance=g,
            role_relevance=r,
            heuristic_global=g,
            llm_global=g,
            embedding_role=r,
            max_focus_sim=focus_sim,
            max_deprioritize_sim=deprio_sim,
        )

    scored = [
        _mk(
            "dec-budget",
            "decision",
            "Przesunięcie budżetu 70 tys. PLN na kontraktora B2B pod kontrakt NovaTech.",
            0.92,
            0.84,
            focus_sim=0.56,
            deprio_sim=0.32,
        ),
        _mk(
            "metric-contract",
            "metric",
            "Kontrakt z NovaTech warty 420 tys. PLN rocznie (+150 tys. PLN upsellu w Q3).",
            0.85,
            0.90,
            focus_sim=0.59,
            deprio_sim=0.30,
        ),
        _mk(
            "risk-sla",
            "risk",
            "Brak zgody NovaTech na obniżenie SLA z 99.98% do 99.9% grozi utratą kontraktu.",
            0.88,
            0.78,
            focus_sim=0.54,
            deprio_sim=0.42,
        ),
        _mk(
            "risk-payflow",
            "risk",
            "Ryzyko przegrania przetargu z konkurencją PayFlow z ceną niższą o 8%.",
            0.86,
            0.80,
            focus_sim=0.55,
            deprio_sim=0.38,
        ),
        _mk(
            "tech-endpoint",
            "discussion_point",
            "Stary endpoint /v1/billing/charge nie obsługuje walut i wymaga /v2/billing/charge.",
            0.70,
            0.62,
            focus_sim=0.45,
            deprio_sim=0.49,
        ),
        _mk(
            "tech-integer-risk",
            "risk",
            "Kolumna amount typu INTEGER w tabeli invoices wymusza zmianę schematu bazy danych.",
            0.82,
            0.60,
            focus_sim=0.44,
            deprio_sim=0.48,
        ),
        _mk(
            "tech-staging-risk",
            "risk",
            (
                "Bałagan w danych testowych na środowisku stagingowym "
                "i brak testów migracji w GitLab CI/CD."
            ),
            0.80,
            0.58,
            focus_sim=0.43,
            deprio_sim=0.50,
        ),
    ]

    exec_selected = select_facts_with_quotas(scored, exec_role, role_threshold=0.55)
    exec_by_id = {s.fact.id: s for s in exec_selected}
    exec_for_you = {s.fact.id for s in exec_selected if s.in_for_you}
    exec_risks = {s.fact.id for s in exec_selected if s.fact.fact_type == "risk"}

    assert "tech-endpoint" not in exec_for_you
    assert "tech-integer-risk" not in exec_for_you
    assert "tech-integer-risk" not in exec_risks
    assert "tech-staging-risk" not in exec_risks
    assert "risk-sla" in exec_risks
    assert "risk-payflow" in exec_risks
    assert "metric-contract" in exec_for_you
    assert "dec-budget" in exec_by_id

    sales_selected = select_facts_with_quotas(scored, sales_role, role_threshold=0.55)
    sales_for_you = {s.fact.id for s in sales_selected if s.in_for_you}
    sales_risks = {s.fact.id for s in sales_selected if s.fact.fact_type == "risk"}

    assert "tech-endpoint" not in sales_for_you
    assert "tech-integer-risk" not in sales_for_you
    assert "tech-integer-risk" not in sales_risks
    assert "tech-staging-risk" not in sales_risks
    assert "risk-sla" in sales_risks
    assert "risk-payflow" in sales_risks
    assert "metric-contract" in sales_for_you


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
                    fact_ids=["F2"],
                    text="Dług techniczny w module CI/CD wymaga refaktoringu.",
                )
            ],
            decisions=[
                _SynthesizedBullet(
                    fact_ids=["F1"],
                    text="Migracja API do mikroserwisów rusza 15.05.",
                )
            ],
            action_items=[
                _SynthesizedActionItem(
                    fact_ids=["F3"],
                    text="Marek przygotuje specyfikację API na staging do piątku.",
                    owner="Marek",
                    deadline="piątek",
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
        fast_synthesis=False,
    )

    assert llm.chat_json_calls == 1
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
    assert doc.action_items[0].utterance_codes == ["U002"]


async def test_fast_synthesis_materializes_sections_and_auto_translates_cross_lang() -> None:
    role = _dev_role()
    selected = [
        SelectedFact(
            fact=ExtractedFact(
                id="f-dec-1",
                fact_type="decision",
                content="Migracja API do mikroserwisów rusza 15.05.",
                utterance_codes=["U001"],
            ),
            global_importance=0.92,
            role_relevance=0.88,
            inclusion_reason="both",
            in_for_you=True,
            section_hint="decisions",
        ),
        SelectedFact(
            fact=ExtractedFact(
                id="f-act-1",
                fact_type="action_item",
                content=(
                    "Kasia (Sales) wyśle do FinPay zaktualizowany harmonogram rolloutu "
                    "do jutra do 12:00."
                ),
                owner="Kasia (Sales)",
                deadline="do jutra do 12:00",
                utterance_codes=["U002"],
            ),
            global_importance=0.86,
            role_relevance=0.60,
            inclusion_reason="global_quota",
            in_for_you=False,
            section_hint="action_items",
        ),
        SelectedFact(
            fact=ExtractedFact(
                id="f-metric-1",
                fact_type="metric",
                content="Opóźnienia PostgreSQL wzrosły przy 800 req/s.",
                utterance_codes=["U003"],
            ),
            global_importance=0.65,
            role_relevance=0.40,
            inclusion_reason="global_quota",
            in_for_you=False,
            section_hint="other_topics",
        ),
    ]

    # 1) Same-language Fast Synthesis: 1 tiny _FastExecutiveSummary chat_json call (num_predict=260)
    llm_fast = MockLLMClient()
    llm_fast.register_handler(
        _FastExecutiveSummary,
        lambda _msgs: _FastExecutiveSummary(
            executive_summary=(
                "Podczas spotkania Arch Sync zatwierdzono start migracji API na 15.05 oraz "
                "przypisano Kasi wysłanie harmonogramu do FinPay."
            )
        ),
    )
    doc_fast = await synthesize_minutes(
        selected,
        meeting_title="Arch Sync",
        role=role,
        output_language="auto",
        detected_language="mixed",
        glossary=[],
        llm=llm_fast,
        num_gpu=99,
        fast_synthesis=True,
    )
    assert llm_fast.chat_json_calls == 1
    assert llm_fast.chat_text_calls == 0
    assert llm_fast.call_log[0]["schema"] == "_FastExecutiveSummary"
    assert llm_fast.call_log[0]["num_predict"] == 380
    assert llm_fast.call_log[0]["num_gpu"] == 99
    assert doc_fast.output_language == "pl"
    assert "Arch Sync" in doc_fast.executive_summary
    assert [b.text for b in doc_fast.decisions] == ["Migracja API do mikroserwisów rusza 15.05."]
    assert [b.text for b in doc_fast.for_you] == ["Migracja API do mikroserwisów rusza 15.05."]
    assert len(doc_fast.action_items) == 1
    assert doc_fast.action_items[0].owner == "Kasia (Sales)"
    assert doc_fast.action_items[0].deadline == "do jutra do 12:00"
    assert "Kasia (Sales)" not in doc_fast.action_items[0].task
    assert "do jutra do 12:00" not in doc_fast.action_items[0].task
    assert "FinPay" in doc_fast.action_items[0].task
    assert len(doc_fast.other_topics) == 1

    # Helper checks for deterministic task cleanup
    assert _derive_action_task(
        "Marek: Przygotuje specyfikację API do piątku.", "Marek", "do piątku"
    ) == "Przygotuje specyfikację API"
    assert _derive_action_task(
        "Marek, doda poprawkę wycieku pamięci do sprintu.", "Marek (Tech Lead)", None
    ) == "Doda poprawkę wycieku pamięci do sprintu."
    assert _derive_action_task(
        "Biorę na siebie przygotowanie raportu KPI do środy.", "Anna", "do środy"
    ) == "Przygotowanie raportu KPI"
    assert _derive_action_task(
        "Anna: Biorę na siebie weryfikację umowy z klientem.", "Anna", None
    ) == "Weryfikację umowy z klientem."
    assert _derive_action_task(
        "Anna odpowiada za potwierdzenie budżetu na replikę.", "Anna", None
    ) == "Potwierdzenie budżetu na replikę."
    assert _derive_action_task(
        "Piotr do wtorku zamyka kwestię dyżuru on-call na koniec października.",
        "Piotr",
        "do wtorku",
    ) == "Zamyka kwestię dyżuru on-call na koniec października."

    # 2) Leaked English CoT or prompt-echo in _FastExecutiveSummary falls back cleanly
    llm_cot = MockLLMClient()
    llm_cot.register_handler(
        _FastExecutiveSummary,
        lambda _msgs: _FastExecutiveSummary(
            executive_summary=(
                "Okay, let's tackle this. The user wants a concise 2-3 sentence summary in Polish."
            )
        ),
    )
    doc_echo = await synthesize_minutes(
        selected,
        meeting_title="Arch Sync",
        role=role,
        output_language="pl",
        detected_language="pl",
        glossary=[],
        llm=llm_cot,
        fast_synthesis=True,
    )
    assert "okay, let's" not in doc_echo.executive_summary.lower()
    assert "the user wants" not in doc_echo.executive_summary.lower()
    assert "Migracja API" in doc_echo.executive_summary

    # 3) Cross-language translation (PL/mixed -> EN) auto-disables Fast Synthesis -> chat_json
    llm_xlang = MockLLMClient()
    llm_xlang.register_handler(
        _SynthesizedMinutesPayload,
        lambda _msgs: _SynthesizedMinutesPayload(
            executive_summary="API microservices migration starts on May 15.",
            decisions=[
                _SynthesizedBullet(
                    fact_ids=["F1"],
                    text="API microservices migration starts on May 15.",
                )
            ],
        ),
    )
    doc_en = await synthesize_minutes(
        selected,
        meeting_title="Arch Sync",
        role=role,
        output_language="en",
        detected_language="pl",
        glossary=[],
        llm=llm_xlang,
        fast_synthesis=True,
    )
    assert llm_xlang.chat_json_calls == 1
    assert llm_xlang.chat_text_calls == 0
    assert doc_en.output_language == "en"
    assert doc_en.decisions[0].text == "API microservices migration starts on May 15."
    assert doc_en.decisions[0].utterance_codes == ["U001"]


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
    assert set(bullet_def["required"]) == {"fact_ids", "text"}
    action_def = payload_schema["$defs"]["_SynthesizedActionItem"]
    assert set(action_def["required"]) == {"fact_ids", "text", "owner", "deadline"}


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
            ),
            _SynthesizedBullet(
                fact_ids=[],
                text="Wymyślony punkt bez dopasowanego faktu i bez kodów wypowiedzi.",
            ),
        ],
        decisions=[
            _SynthesizedBullet(
                fact_ids=[],
                text="all decision facts",
            ),
            _SynthesizedBullet(
                fact_ids=["f-dec"],
                text="all decision facts",  # Even with valid fact_id, prompt echo MUST be dropped!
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
                deadline=None,
            ),
        ],
        risks_and_questions=[
            _SynthesizedBullet(
                fact_ids=[],
                text="all risk and open_question facts",
            ),
        ],
        other_topics=[
            _SynthesizedBullet(
                fact_ids=[],
                text="remaining discussion_point / metric facts not already placed in `for_you`",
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
        fast_synthesis=False,
    )
    assert "PgBouncer" in doc.executive_summary
    assert len(doc.for_you) == 1
    assert len(doc.decisions) == 1
    assert doc.decisions[0].utterance_codes == ["U001"]


def test_reconcile_rejects_multi_fact_glued_blobs_and_materializes_1_to_1() -> None:
    role = _dev_role()
    action_facts = [
        SelectedFact(
            fact=ExtractedFact(
                id=f"f-act-{i}",
                fact_type="action_item",
                content=content,
                owner=owner,
                deadline=deadline,
                topic_tags=["Q4"],
                utterance_codes=[f"U00{i}"],
            ),
            global_importance=0.86,
            role_relevance=0.70,
            inclusion_reason="global_quota",
            in_for_you=(i <= 2),
            section_hint="action_items",
        )
        for i, (content, owner, deadline) in enumerate(
            [
                ("Marek rozpisze zadania na PgBouncer jutro.", "Marek", "jutro"),
                ("Piotr ustali grafik dyżuru on-call do wtorku.", "Piotr", "do wtorku"),
                ("Kasia napisze do NovaMart w sprawie faktur dziś.", "Kasia", "dziś"),
                ("Tomek przygotuje listę quick-winów do piątku.", "Tomek", "do piątku"),
                ("Anna potwierdzi budżet na replikę w czwartek.", "Anna", "w czwartek"),
            ],
            start=1,
        )
    ]
    decision_facts = [
        SelectedFact(
            fact=ExtractedFact(
                id="f-dec-1",
                fact_type="decision",
                content="Wdrażamy PgBouncer i replikę read-only przed końcem października.",
                topic_tags=["PostgreSQL"],
                utterance_codes=["U010"],
            ),
            global_importance=0.92,
            role_relevance=0.88,
            inclusion_reason="both",
            in_for_you=True,
            section_hint="decisions",
        ),
        SelectedFact(
            fact=ExtractedFact(
                id="f-dec-2",
                fact_type="decision",
                content="Pełny redesign wizarda przesuwamy na Q1 przyszłego roku.",
                topic_tags=["onboarding"],
                utterance_codes=["U011"],
            ),
            global_importance=0.89,
            role_relevance=0.60,
            inclusion_reason="global_quota",
            in_for_you=False,
            section_hint="decisions",
        ),
    ]
    selected = [*action_facts, *decision_facts]

    # Simulate an LLM gluing all 5 people's action items into one blob and both decisions into one
    glued_payload = _SynthesizedMinutesPayload(
        executive_summary="Zespół podsumował ustalenia oraz przypisał zadania na Q4.",
        for_you=[
            _SynthesizedBullet(
                fact_ids=["F1", "F2", "F6"],
                text="Glued blob combining Marek, Piotr, and PgBouncer decision.",
            )
        ],
        decisions=[
            _SynthesizedBullet(
                fact_ids=["F6", "F7"],
                text="Glued blob combining PgBouncer and onboarding wizard decisions.",
            )
        ],
        action_items=[
            _SynthesizedActionItem(
                fact_ids=["F1", "F2", "F3", "F4", "F5"],
                text=(
                    "Marek rozpisze PgBouncer, Piotr ogarnie on-call, Kasia napisze do NovaMart, "
                    "Tomek przygotuje quick-winy, a Anna potwierdzi budżet."
                ),
                owner="Marek",
                deadline="jutro",
            )
        ],
    )

    doc = _reconcile_minutes_document(
        glued_payload,
        selected,
        meeting_title="PayFlow Q4 Planning",
        role=role,
        output_language="pl",
    )

    # All glued blobs rejected and deterministically materialized 1:1!
    assert len(doc.action_items) == 5
    assert [a.owner for a in doc.action_items] == ["Marek", "Piotr", "Kasia", "Tomek", "Anna"]
    assert all(len(a.utterance_codes) == 1 for a in doc.action_items)
    assert all("Glued blob" not in b.text for b in (*doc.for_you, *doc.decisions))
    assert len(doc.decisions) == 2
    assert [b.utterance_codes for b in doc.decisions] == [["U010"], ["U011"]]
    assert len(doc.for_you) == 3
    assert [b.utterance_codes for b in doc.for_you] == [["U001"], ["U002"], ["U010"]]


def test_derive_action_task_strips_dangling_trailing_prepositions() -> None:
    assert (
        _derive_action_task(
            "Umówienie sync z liderem zespołu Data Science na",
            "Anna",
            None,
        )
        == "Umówienie sync z liderem zespołu Data Science"
    )
    assert (
        _derive_action_task(
            "Anna: Umówienie sync z liderem zespołu Data Science na jutro rano.",
            "Anna",
            "jutro rano",
        )
        == "Umówienie sync z liderem zespołu Data Science"
    )
    assert (
        _derive_action_task(
            "Kasia wyśle zaktualizowany harmonogram do piątku.",
            "Kasia",
            "piątku",
        )
        == "Wyśle zaktualizowany harmonogram"
    )
    assert (
        _derive_action_task(
            "Send updated rollout schedule by Friday.",
            None,
            "Friday",
        )
        == "Send updated rollout schedule"
    )
    assert (
        _derive_action_task(
            "Schedule architecture sync with Data Science lead on",
            None,
            None,
        )
        == "Schedule architecture sync with Data Science lead"
    )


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
    # With selective_llm_verification=True (default), b-ok (supported + high overlap) is skipped,
    # so batch candidate #1 is b-bad-num (partial) and #2 is a-bad-owner (partial).
    llm = MockLLMClient()
    llm.register_handler(
        _BatchVerificationResult,
        lambda _msgs: _BatchVerificationResult(
            judgments=[
                _BulletJudgment(
                    idx=1,
                    status="unsupported",
                    note="Cost 999999 PLN is fabricated.",
                ),
                _BulletJudgment(idx=2, status="partial", note="Owner mismatch."),
            ]
        ),
    )

    # Non-strict mode: keeps unsupported bullets with warning status & note
    non_strict_cfg = PipelineConfig(enable_llm_verification=True, strict_verification=False)
    flagged_doc, flagged_metrics = await verify_minutes_document(
        draft, utts, non_strict_cfg, llm
    )
    flagged_dec = {b.id: b for b in flagged_doc.decisions}
    assert flagged_dec["b-ok"].verification_status == "supported"
    assert flagged_dec["b-bad-num"].verification_status == "unsupported"
    assert flagged_dec["b-no-cite"].verification_status == "unsupported"
    assert flagged_metrics["dropped_unsupported_count"] == 0
    assert flagged_metrics["unsupported_count"] == 2
    assert flagged_metrics["stage2_skipped_count"] == 1
    assert flagged_metrics["stage2_verified_count"] == 2

    # Strict mode: drops both unsupported bullets and reports dropped_unsupported_count == 2
    strict_cfg = PipelineConfig(enable_llm_verification=True, strict_verification=True)
    strict_doc, strict_metrics = await verify_minutes_document(draft, utts, strict_cfg, llm)
    assert [b.id for b in strict_doc.decisions] == ["b-ok"]
    assert strict_metrics["dropped_unsupported_count"] == 2
    assert strict_metrics["unsupported_count"] == 0


async def test_verifier_selective_deduped_stage2_and_overlap() -> None:
    utts = _sample_utterances()
    assert _content_overlap_score("Migracja API rusza 15.05.", [utts[0]]) >= 0.80
    assert (
        _content_overlap_score("Podpisano kontrakt chmurowy z Amazon na dwa lata.", [utts[0]])
        < 0.40
    )

    # Identical verbatim high-overlap bullet duplicated in for_you & decisions -> skipped!
    # Identical low-overlap bullet duplicated in for_you & risks -> verified ONCE, copied to BOTH!
    # LLM-rewritten bullet (not in source_fact_texts) -> verified even with high overlap!
    verbatim_text = "Migracja API rusza 15.05."
    low_overlap_text = "Podpisano kontrakt chmurowy z zewnętrznym dostawcą."
    rewritten_text = "Zespół zdecydował o rozpoczęciu migracji API w dniu 15.05."

    draft = MinutesDocument(
        meeting_title="Dedup Verify Sync",
        role_name="Engineering Manager",
        output_language="pl",
        executive_summary="Podsumowanie.",
        for_you=[
            BulletItem(
                id="b-fy-01",
                text=verbatim_text,
                fact_type="decision",
                utterance_codes=["U001"],
            ),
            BulletItem(
                id="b-fy-02",
                text=low_overlap_text,
                fact_type="risk",
                utterance_codes=["U003"],
            ),
        ],
        decisions=[
            BulletItem(
                id="b-dec-01",
                text=verbatim_text,
                fact_type="decision",
                utterance_codes=["U001"],
            ),
            BulletItem(
                id="b-dec-02",
                text=rewritten_text,
                fact_type="decision",
                utterance_codes=["U001"],
            ),
        ],
        risks_and_questions=[
            BulletItem(
                id="b-rq-01",
                text=low_overlap_text,
                fact_type="risk",
                utterance_codes=["U003"],
            ),
        ],
    )

    captured_prompts: list[str] = []

    def _judge(msgs: list[dict[str, str]]) -> _BatchVerificationResult:
        captured_prompts.append(msgs[1]["content"])
        return _BatchVerificationResult(
            judgments=[
                _BulletJudgment(
                    idx=1,
                    status="unsupported",
                    note="Brak wzmianki o kontrakcie chmurowym.",
                ),
                _BulletJudgment(idx=2, status="supported", note=""),
            ]
        )

    llm = MockLLMClient()
    llm.register_handler(_BatchVerificationResult, _judge)

    cfg = PipelineConfig(
        enable_llm_verification=True,
        selective_llm_verification=True,
        strict_verification=False,
    )
    verified_doc, metrics = await verify_minutes_document(
        draft,
        utts,
        cfg,
        llm,
        num_gpu=99,
        source_fact_texts={verbatim_text.lower(), low_overlap_text.lower()},
    )

    assert llm.chat_json_calls == 1
    assert llm.call_log[0]["num_gpu"] == 99
    # Only 2 unique candidates sent (#1 low-overlap deduped once, #2 rewritten), 1 skipped!
    assert metrics["stage2_verified_count"] == 2
    assert metrics["stage2_skipped_count"] == 1
    assert captured_prompts[0].count("Podpisano kontrakt chmurowy") == 1
    assert "Migracja API rusza 15.05." not in captured_prompts[0]
    assert "Bullet #1" in captured_prompts[0]
    assert "Bullet #2" in captured_prompts[0]

    # Duplicate low-overlap bullet received the exact same Stage 2 verdict in BOTH sections!
    assert verified_doc.for_you[1].verification_status == "unsupported"
    assert verified_doc.risks_and_questions[0].verification_status == "unsupported"
    assert (
        verified_doc.for_you[1].verification_note
        == verified_doc.risks_and_questions[0].verification_note
    )
    # Verbatim high-overlap bullets stayed supported without Stage 2 call
    assert verified_doc.for_you[0].verification_status == "supported"
    assert verified_doc.decisions[0].verification_status == "supported"
    # Rewritten bullet verified as supported
    assert verified_doc.decisions[1].verification_status == "supported"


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
                _BulletJudgment(idx=1, status="supported", note=""),
                _BulletJudgment(idx=2, status="supported", note=""),
            ]
        )

    llm = MockLLMClient()
    llm.register_handler(_BatchVerificationResult, _capture_and_judge)

    cfg = PipelineConfig(
        enable_llm_verification=True,
        selective_llm_verification=False,
        strict_verification=False,
    )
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


def test_verifier_percentage_written_numbers_and_localized_stage1_notes() -> None:
    # Direct helper checks for % -> procent/percent and Polish/English written-out 1..12
    assert _number_appears_in_source("42%", "42 procent użytkowników odpada w onboardingu.") is True
    assert _number_appears_in_source("3,1%", "Churn spadł do 3.1 procenta w tym kwartale.") is True
    assert _number_appears_in_source("18%", "MRR increased by 18 percent quarter over quarter.")
    assert _number_appears_in_source("2", "W minionym miesiącu były dwa większe incydenty.")
    assert _number_appears_in_source("2", "Drugiego dnia uruchomiliśmy migrację.") is True
    assert _number_appears_in_source("3", "W trzecim kwartale wdrożymy nową wersję.") is True
    assert _number_appears_in_source("12", "We onboarded twelve enterprise clients.") is True
    assert _number_appears_in_source("2024", "Przesuwamy na Q1 przyszłego roku.") is False
    assert _number_appears_in_source("2%", "W 2024 roku startujemy.") is False

    utts = [
        Utterance(
            utterance_code="U001",
            seq_index=0,
            speaker="Anna",
            start_char=0,
            end_char=80,
            text=(
                "Aż 42 procent użytkowników odpada na trzecim kroku onboardingu, "
                "churn to 3,1 procenta."
            ),
        ),
        Utterance(
            utterance_code="U002",
            seq_index=1,
            speaker="Marek",
            start_char=81,
            end_char=160,
            text="Mieliśmy dwa większe incydenty na produkcji w tym miesiącu.",
        ),
    ]

    # Polish doc: valid %, written numbers -> supported; real mismatches -> Polish Stage 1 notes
    pl_doc = MinutesDocument(
        meeting_title="PayFlow Sync",
        role_name="Product Manager",
        output_language="pl",
        executive_summary="Podsumowanie.",
        decisions=[
            BulletItem(
                id="b-pct-written",
                text="42% użytkowników odpada na kroku 3 onboardingu (churn 3,1%).",
                fact_type="metric",
                utterance_codes=["U001"],
            ),
            BulletItem(
                id="b-two-inc",
                text="W tym miesiącu wystąpiły 2 większe incydenty na produkcji.",
                fact_type="risk",
                utterance_codes=["U002"],
            ),
            BulletItem(
                id="b-bad-year",
                text="Redesign wizarda przesunięty na Q1 2024.",
                fact_type="decision",
                utterance_codes=["U001"],
            ),
            BulletItem(
                id="b-missing-cite",
                text="Brak cytowania.",
                fact_type="decision",
                utterance_codes=[],
            ),
        ],
        action_items=[
            ActionItem(
                id="a-bad-owner",
                text="Sprawdzić incydenty na produkcji.",
                owner="Zygmunt",
                task="Sprawdzić incydenty na produkcji",
                utterance_codes=["U002"],
            ),
        ],
    )

    verified_pl, _ = ground_and_verify_deterministic(pl_doc, utts)
    dec_pl = {b.id: b for b in verified_pl.decisions}
    assert dec_pl["b-pct-written"].verification_status == "supported"
    assert dec_pl["b-pct-written"].verification_note is None
    assert dec_pl["b-two-inc"].verification_status == "supported"
    assert dec_pl["b-two-inc"].verification_note is None

    assert dec_pl["b-bad-year"].verification_status == "partial"
    assert dec_pl["b-bad-year"].verification_note == (
        "Niepotwierdzona wartość lub data w cytowanym fragmencie: 2024."
    )
    assert dec_pl["b-missing-cite"].verification_status == "unsupported"
    assert dec_pl["b-missing-cite"].verification_note == "Brak cytowań źródłowych."
    assert verified_pl.action_items[0].verification_status == "partial"
    assert verified_pl.action_items[0].verification_note == (
        "Właściciel 'Zygmunt' nie występuje w cytowanych wypowiedziach."
    )

    # English document preserves English Stage 1 notes
    en_doc = pl_doc.model_copy(update={"output_language": "en"})
    verified_en, _ = ground_and_verify_deterministic(en_doc, utts)
    dec_en = {b.id: b for b in verified_en.decisions}
    assert dec_en["b-bad-year"].verification_note == "Unmatched numeric/date values: 2024."
    assert dec_en["b-missing-cite"].verification_note == "Missing utterance citations."
    assert verified_en.action_items[0].verification_note == (
        "Owner 'Zygmunt' not found in cited utterances."
    )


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
                        utterance_codes=["U004"],
                        base_global_importance=0.55,
                    )
                ]
            )
        return ChunkExtractionResponse(
            facts=[
                RawExtractedFact(
                    fact_type="decision",
                    content="Migracja API do mikroserwisów rusza 15.05.",
                    utterance_codes=["U001"],
                    base_global_importance=0.92,
                ),
                RawExtractedFact(
                    fact_type="action_item",
                    content="Przygotować specyfikację API i plan deploymentu na staging.",
                    owner="Marek",
                    deadline="piątek",
                    utterance_codes=["U002"],
                    base_global_importance=0.86,
                ),
                RawExtractedFact(
                    fact_type="risk",
                    content="Ryzyko przekroczenia budżetu 50000 PLN i terminy wydań w Q3.",
                    utterance_codes=["U003"],
                    base_global_importance=0.82,
                ),
                RawExtractedFact(
                    fact_type="decision",
                    content="Priorytetem roadmapy jest feedback klientów i stabilizacja v2.",
                    utterance_codes=["U005"],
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


async def test_orchestrator_skips_chunk_embeddings_when_deep_scan_disabled(tmp_path: Path) -> None:
    db_path = tmp_path / "skip_chunk_emb.db"
    settings = Settings(db_path=db_path)
    db = Database(db_path)
    db.init_db(seed_presets=True)

    meetings_repo = MeetingRepository(db)
    meeting = meetings_repo.create_meeting(
        title="Skip Chunk Embed Sync",
        parsed=_sample_parsed_transcript(),
        source_filename="skip.txt",
    )

    llm = MockLLMClient()
    _register_deterministic_extraction(llm)
    orchestrator = PipelineOrchestrator(db=db, llm=llm, settings=settings)

    # Run 1: enable_deep_scan=False -> chunks MUST NOT be embedded!
    cfg_no_ds = PipelineConfig(
        model_profile="fast_4gb",
        enable_deep_scan=False,
        enable_embeddings=True,
        enable_llm_scoring=False,
        enable_llm_verification=False,
        fast_synthesis=True,
    )
    run_1 = await orchestrator.run_meeting_minutes(meeting.id, "preset-pm", cfg_no_ds)
    assert run_1.metrics["cache_hit"] is False
    stored_chunks_r1 = meetings_repo.get_chunks(meeting.id)
    assert len(stored_chunks_r1) >= 1
    assert all(emb is None for _, emb in stored_chunks_r1)

    # Verify num_gpu=99 for fast_4gb was forwarded to extraction & Fast Synthesis summary
    chat_entries = [e for e in llm.call_log if e["method"] in ("chat_json", "chat_text")]
    assert len(chat_entries) >= 2
    assert all(e["num_gpu"] == 99 for e in chat_entries)
    assert any(
        e["schema"] == "_FastExecutiveSummary" and e["num_predict"] == 380
        for e in chat_entries
    )

    # Run 2: enable_deep_scan=True -> base cache HIT + on-demand chunk embed backfill!
    cfg_with_ds = cfg_no_ds.model_copy(update={"enable_deep_scan": True})
    run_2 = await orchestrator.run_meeting_minutes(meeting.id, "preset-dev", cfg_with_ds)
    assert run_2.metrics["cache_hit"] is True
    assert run_2.metrics["deep_scan_enabled"] is True
    assert run_2.metrics["deep_scan_facts_count"] == 1
    stored_chunks_r2 = meetings_repo.get_chunks(meeting.id)
    assert all(emb is not None and emb.size > 0 for _, emb in stored_chunks_r2)


def test_scorer_word_boundary_expansion_and_no_overfitted_terms() -> None:
    from backend.app.pipeline.scorer import (
        _DEPRIO_EXPANSION_RULES,
        _FOCUS_EXPANSION_RULES,
        _expand_role_queries,
    )

    # Ensure dataset-overfitted terms were purged from expansion rules
    all_protos = " ".join(proto for _, proto in (*_FOCUS_EXPANSION_RULES, *_DEPRIO_EXPANSION_RULES))
    for banned in ("Black Friday", "BLIK", "Czechia", "PgBouncer", "Sunday laptop"):
        assert banned.lower() not in all_protos.lower()

    # Word-boundary regexes must NOT trigger "api" on "kapitał"/"zapis" or "ux" on "linux"
    assert _expand_role_queries(["kapitał zakładowy"], _FOCUS_EXPANSION_RULES) == [
        "kapitał zakładowy"
    ]
    assert _expand_role_queries(["zapis danych"], _FOCUS_EXPANSION_RULES) == ["zapis danych"]
    assert _expand_role_queries(["linux kernel"], _FOCUS_EXPANSION_RULES) == ["linux kernel"]

    # Real standalone "API" and "UX" DO trigger expansion
    api_q = _expand_role_queries(["integracja API"], _FOCUS_EXPANSION_RULES)[0]
    ux_q = _expand_role_queries(["badania UX"], _FOCUS_EXPANSION_RULES)[0]
    assert "system architecture" in api_q
    assert "user experience" in ux_q


def test_selector_tier1_cap_tier2c_risk_only_and_tier1_for_you_fallback() -> None:
    def _mk(fid: str, ftype: Any, g: float, r: float) -> ScoredFact:
        return ScoredFact(
            fact=ExtractedFact(
                id=fid,
                fact_type=ftype,
                content=f"Ustalenie numer {fid} dotyczące roadmapy.",
                utterance_codes=["U001"],
                base_global_importance=g,
            ),
            global_importance=g,
            role_relevance=r,
            heuristic_global=g,
            llm_global=g,
            embedding_role=r,
        )

    # 1) 2-hour meeting: 40 Tier-1 decisions with max_bullets=10 -> capped at max(20, 24) = 24
    pm_role = _pm_role().model_copy(update={"max_bullets": 10})
    many_decisions = [_mk(f"d-{i:02d}", "decision", 0.90, 0.30) for i in range(40)]
    selected_2h = select_facts_with_quotas(many_decisions, pm_role)
    assert len(selected_2h) == 24

    # 2) Tier 2C: existing open_question must NOT suppress surfacing a relevant risk for Sales
    sales_role = RoleProfile(
        id="preset-sales",
        name="Sprzedaż",
        focus_topics=["klient", "budżet"],
        deprioritize=["refaktoring"],
        always_include=["decision", "action_item"],
        detail_level="medium",
        max_bullets=10,
    )
    sales_scored = [
        _mk("d1", "decision", 0.90, 0.75),
        _mk("q1", "open_question", 0.65, 0.80),  # enters via dedicated role quota
        _mk("r1", "risk", 0.82, 0.50),  # must still be surfaced by Tier 2C!
    ]
    sel_sales = select_facts_with_quotas(sales_scored, sales_role, role_threshold=0.55)
    assert "r1" in {s.fact.id for s in sel_sales}

    # 3) All facts in Tier 1 with role_relevance in [0.42, 0.55) -> fallback populates `for_you`
    tier1_only = [
        _mk("d1", "decision", 0.90, 0.46),
        _mk("d2", "decision", 0.88, 0.35),
    ]
    sel_fallback = select_facts_with_quotas(tier1_only, pm_role, role_threshold=0.55)
    for_you_ids = {s.fact.id for s in sel_fallback if s.in_for_you}
    assert for_you_ids == {"d1"}


def test_synthesizer_ponglish_not_rejected_and_scoped_action_inference() -> None:
    from backend.app.pipeline.synthesizer import _infer_action_fields

    # Diacritic-free Ponglish bullet must NOT be falsely rejected in PL mode
    assert (
        _is_prompt_echo_or_placeholder(
            "Deploy the new API gateway on staging with circuit breaker",
            "pl",
        )
        is False
    )
    # Multi-sentence quote must be scoped so Piotr's deadline doesn't leak onto Anna's action
    owner, deadline = _infer_action_fields(
        "Anna",
        None,
        texts=["Anna odpowiada za rozmowę z CFO."],
        quotes=[
            "Piotr do wtorku zamyka dyżur on-call. "
            "Kasia wyśle raport dziś. Ja biorę na siebie rozmowę z CFO."
        ],
    )
    assert owner == "Anna"
    assert deadline is None


@pytest.mark.asyncio
async def test_verifier_adjacent_turn_scaling_fleeting_e_stage2_clear_and_exec_summary() -> None:
    from backend.app.pipeline.verifier import _owner_appears_in_sources

    # 1) Numeric boundaries + tys./k/mln scaling
    assert _number_appears_in_source("2", "W 2024 roku wdrożyliśmy 42 funkcje.") is False
    assert _number_appears_in_source("10 000", "Budżet wynosi 10 tysięcy złotych.") is True
    assert _number_appears_in_source("10 tys.", "Budżet wynosi 10 000 PLN.") is True
    assert _number_appears_in_source("1,5 mln", "Przychód roczny to 1 500 000 PLN.") is True
    assert _number_appears_in_source("1500000", "Przychód roczny to 1.5 mln PLN.") is True

    # 2) Polish fleeting-e owner matching
    utts_fleeting = [
        Utterance(
            utterance_code="U001",
            seq_index=0,
            speaker="Anna",
            start_char=0,
            end_char=80,
            text="Przypiszmy to do Marka, Tomka oraz Pawła przed wdrożeniem.",
        )
    ]
    assert _owner_appears_in_sources("Marek", utts_fleeting) is True
    assert _owner_appears_in_sources("Tomek", utts_fleeting) is True
    assert _owner_appears_in_sources("Paweł", utts_fleeting) is True

    # 3) Adjacent seq_index - 1 grounding + 5-digit code + deduplicated metrics + exec summary check
    utts = [
        Utterance(
            utterance_code="U9999",
            seq_index=0,
            speaker="Anna",
            start_char=0,
            end_char=70,
            text="Czy budżet 10 tysięcy złotych na nowy serwer jest zatwierdzony?",
        ),
        Utterance(
            utterance_code="U10000",
            seq_index=1,
            speaker="Marek",
            start_char=71,
            end_char=130,
            text="Tak, zatwierdzamy i dopilnuję wdrożenia na serwerze.",
        ),
    ]
    shared_act_text = "Marek dopilnuje wdrożenia serwera w budżecie 10 000 PLN."
    draft = MinutesDocument(
        meeting_title="Budget Sync",
        role_name="Engineering Manager",
        output_language="pl",
        executive_summary="Zatwierdzono budżet 10 000 PLN oraz dodatkowy koszt 888888 PLN.",
        for_you=[
            BulletItem(
                id="fy-1",
                text=shared_act_text,
                fact_type="action_item",
                utterance_codes=["U10000"],
            )
        ],
        action_items=[
            ActionItem(
                id="act-1",
                text=shared_act_text,
                owner="Marek",
                task="Dopilnuje wdrożenia serwera",
                deadline="w piątek",  # Not in U10000 -> soft Stage-1 partial
                utterance_codes=["U10000"],
            )
        ],
    )
    s1_doc, s1_metrics = ground_and_verify_deterministic(draft, utts)
    # Adjacent U9999 auto-attached because "10 000" matches "10 tysięcy" in seq_index - 1!
    assert s1_doc.for_you[0].utterance_codes == ["U9999", "U10000"]
    assert len(s1_doc.for_you[0].source_spans) == 2
    assert s1_doc.for_you[0].verification_status == "supported"
    # Metrics deduplicated: only 1 unique bullet across for_you + action_items!
    assert s1_metrics["total_bullets"] == 1
    # Executive summary check flags ungrounded 888888 while grounding 10 000
    assert s1_metrics["executive_summary_grounded"] is False
    assert "888888" in s1_metrics["executive_summary_unmatched_numbers"]
    assert "10 000" not in s1_metrics["executive_summary_unmatched_numbers"]

    # 4) Stage-2 prefers ActionItem (verifying owner/deadline) and clears soft Stage-1 partial
    draft_soft_partial = MinutesDocument(
        meeting_title="Budget Sync",
        role_name="Engineering Manager",
        output_language="pl",
        executive_summary="Zatwierdzono budżet 10 000 PLN.",
        for_you=[
            BulletItem(
                id="fy-soft",
                text="Marek dopilnuje wdrożenia w 14 dni.",
                fact_type="action_item",
                utterance_codes=["U10000"],
            )
        ],
        action_items=[
            ActionItem(
                id="act-soft",
                text="Marek dopilnuje wdrożenia w 14 dni.",
                owner="Marek",
                task="Dopilnuje wdrożenia",
                deadline="za dwa tygodnie",
                utterance_codes=["U10000"],
            )
        ],
    )
    captured_stage2: list[str] = []
    llm = MockLLMClient()
    llm.register_handler(
        _BatchVerificationResult,
        lambda msgs: (
            captured_stage2.append(msgs[1]["content"])
            or _BatchVerificationResult(
                judgments=[_BulletJudgment(idx=1, status="supported", note="")]
            )
        ),
    )
    cfg = PipelineConfig(enable_llm_verification=True, selective_llm_verification=True)
    s2_doc, s2_metrics = await verify_minutes_document(draft_soft_partial, utts, cfg, llm)
    assert "owner=Marek | deadline=za dwa tygodnie" in captured_stage2[0]
    assert s2_doc.action_items[0].verification_status == "supported"
    assert s2_doc.action_items[0].verification_note is None
    assert s2_metrics["executive_summary_grounded"] is True
    assert s2_metrics["total_bullets"] == 1


@pytest.mark.asyncio
async def test_orchestrator_cache_key_invalidation_and_concurrent_lock(tmp_path: Path) -> None:
    import asyncio

    db_path = tmp_path / "cache_lock.db"
    settings = Settings(db_path=db_path)
    db = Database(db_path)
    db.init_db(seed_presets=True)
    meeting = MeetingRepository(db).create_meeting(
        title="Cache & Lock Sync",
        parsed=_sample_parsed_transcript(),
    )

    llm = MockLLMClient()
    _register_deterministic_extraction(llm)
    orchestrator = PipelineOrchestrator(db=db, llm=llm, settings=settings)

    cfg = PipelineConfig(
        model_profile="fast_4gb",
        enable_embeddings=True,
        enable_llm_scoring=False,
        enable_llm_verification=False,
        fast_synthesis=True,
    )

    # 1) Concurrent cold-cache runs serialize via per-meeting asyncio.Lock -> extract once!
    r1, r2 = await asyncio.gather(
        orchestrator.run_meeting_minutes(meeting.id, "preset-pm", cfg),
        orchestrator.run_meeting_minutes(meeting.id, "preset-dev", cfg),
    )
    assert sorted([r1.metrics["cache_hit"], r2.metrics["cache_hit"]]) == [False, True]
    ext_calls_after_concurrent = sum(
        1 for e in llm.call_log if e.get("schema") == "ChunkExtractionResponse"
    )
    assert ext_calls_after_concurrent == 1
    assert all(
        e["think"] is False
        for e in llm.call_log
        if e.get("schema") == "ChunkExtractionResponse"
    )

    # 2) Changing enable_embeddings invalidates cache
    r_no_emb = await orchestrator.run_meeting_minutes(
        meeting.id,
        "preset-pm",
        cfg.model_copy(update={"enable_embeddings": False}),
    )
    assert r_no_emb.metrics["cache_hit"] is False

    # 3) Adding a glossary term invalidates cache
    from backend.app.models.schemas import GlossaryTermCreate

    orchestrator.glossary.create_term(
        GlossaryTermCreate(term="NEWTERM", expansion="New Domain Term")
    )
    r_gloss = await orchestrator.run_meeting_minutes(
        meeting.id,
        "preset-pm",
        cfg.model_copy(update={"enable_embeddings": False}),
    )
    assert r_gloss.metrics["cache_hit"] is False
