"""Unit and integration tests for eval/metrics.py and eval/run_eval.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from backend.app.config import Settings
from backend.app.llm import MockLLMClient, OllamaClient
from backend.app.models.schemas import (
    ActionItem,
    BulletItem,
    MinutesDocument,
    SourceSpan,
)
from eval.metrics import (
    aggregate_by_language,
    aggregate_by_model,
    aggregate_by_variant,
    compute_ablation_deltas,
    compute_role_ndcg_at_k,
    compute_role_personalization_lift,
    evaluate_minutes_run,
    lexical_similarity,
    semantic_match_score,
)
from eval.run_eval import build_llm_client
from eval.run_eval import main as run_eval_main


def _sample_span(code: str = "U001") -> SourceSpan:
    return SourceSpan(
        utterance_code=code,
        speaker="Anna Kowalska",
        start_sec=10.0,
        end_sec=20.0,
        start_char=0,
        end_char=40,
        quote="Sample quote",
    )


def _sample_gold() -> dict:
    return {
        "meeting_id": "test_meeting",
        "title": "Test Sprint Planning",
        "language": "pl",
        "transcript_file": "transcript.txt",
        "glossary_terms": [],
        "gold_decisions": [
            {
                "id": "D1",
                "text": "Migracja na Stripe Webhook v3 oraz polling 3DS2 co 3 sekundy.",
                "keywords": ["Stripe Webhook v3", "3DS2", "polling"],
                "speaker": "Anna Kowalska",
            },
            {
                "id": "D2",
                "text": "Odłożenie trybu ciemnego do backlogu Q3 na rzecz eksportu CSV.",
                "keywords": ["tryb ciemny", "Q3", "CSV"],
                "speaker": "Anna Kowalska",
            },
        ],
        "gold_action_items": [
            {
                "id": "A1",
                "owner": "Tomasz Nowak",
                "task": "Skonfigurować sandbox Stripe na stagingu dla QA.",
                "deadline": "5 maja",
                "keywords": ["sandbox", "Stripe", "staging"],
            },
            {
                "id": "A2",
                "owner": "Karolina Wiśniewska",
                "task": "Dostarczyć komponent pollingu 3DS2 na dev.",
                "deadline": "7 maja",
                "keywords": ["polling", "3DS2", "dev"],
            },
        ],
        "gold_risks": [
            {
                "id": "R1",
                "text": "Ryzyko przekroczenia 30-sekundowego timeoutu na Nginx przy eksporcie CSV.",
                "keywords": ["timeout", "Nginx", "CSV"],
            }
        ],
        "role_gold": {
            "preset-dev": {
                "must_surface": [
                    "Migracja na Stripe Webhook v3 oraz polling 3DS2 co 3 sekundy.",
                    "Ryzyko timeoutu na Nginx przy eksporcie CSV.",
                ],
                "low_priority": [
                    "Demo wewnętrzne dla Customer Success w piątek.",
                ],
            },
            "preset-pm": {
                "must_surface": [
                    "Odłożenie trybu ciemnego do Q3 na rzecz eksportu CSV dla klientów.",
                    "Demo wewnętrzne dla Customer Success w piątek.",
                ],
                "low_priority": [
                    "Szczegóły konfiguracji timeoutu Nginx.",
                ],
            },
        },
    }


# ---------------------------------------------------------------------------
# Unit Tests: Matching, Grounding, Role Ranking, and Aggregations
# ---------------------------------------------------------------------------


class TestEvalMetrics:
    def test_lexical_and_semantic_matching(self) -> None:
        score = lexical_similarity(
            "Zdecydowano o migracji na Stripe Webhook v3 z pollingiem 3DS2.",
            "Migracja na Stripe Webhook v3 oraz polling 3DS2 co 3 sekundy.",
            keywords=["Stripe Webhook v3", "3DS2", "polling"],
        )
        assert score >= 0.7

        unrelated = lexical_similarity(
            "Zamówiliśmy pizzę na piątkowy obiad.",
            "Migracja na Stripe Webhook v3 oraz polling 3DS2.",
            keywords=["Stripe Webhook v3", "3DS2", "polling"],
        )
        assert unrelated < 0.15

        emb_score = semantic_match_score(
            "Short paraphrase",
            "Different wording",
            pred_embedding=[1.0, 0.0, 0.0],
            gold_embedding=[0.98, 0.2, 0.0],
        )
        assert emb_score > 0.95

    def test_perfect_match_metrics(self) -> None:
        gold = _sample_gold()
        doc = MinutesDocument(
            meeting_title="Test Sprint Planning",
            role_name="Software Developer",
            output_language="pl",
            executive_summary="Ustalono zakres sprintu.",
            for_you=[
                BulletItem(
                    id="b1",
                    text="Migracja na Stripe Webhook v3 oraz polling 3DS2 co 3 sekundy.",
                    fact_type="decision",
                    utterance_codes=["U001"],
                    source_spans=[_sample_span("U001")],
                    verification_status="supported",
                ),
                BulletItem(
                    id="b2",
                    text=(
                        "Ryzyko przekroczenia 30-sekundowego timeoutu "
                        "na Nginx przy eksporcie CSV."
                    ),
                    fact_type="risk",
                    utterance_codes=["U002"],
                    source_spans=[_sample_span("U002")],
                    verification_status="supported",
                ),
            ],
            decisions=[
                BulletItem(
                    id="b1",
                    text="Migracja na Stripe Webhook v3 oraz polling 3DS2 co 3 sekundy.",
                    fact_type="decision",
                    utterance_codes=["U001"],
                    source_spans=[_sample_span("U001")],
                    verification_status="supported",
                ),
                BulletItem(
                    id="b3",
                    text="Odłożenie trybu ciemnego do backlogu Q3 na rzecz eksportu CSV.",
                    fact_type="decision",
                    utterance_codes=["U003"],
                    source_spans=[_sample_span("U003")],
                    verification_status="supported",
                ),
            ],
            action_items=[
                ActionItem(
                    id="a1",
                    text="Tomasz Nowak skonfiguruje sandbox Stripe na stagingu do 5 maja.",
                    owner="Tomasz Nowak",
                    task="Skonfigurować sandbox Stripe na stagingu dla QA.",
                    deadline="5 maja",
                    utterance_codes=["U004"],
                    source_spans=[_sample_span("U004")],
                    verification_status="supported",
                ),
                ActionItem(
                    id="a2",
                    text="Karolina Wiśniewska dostarczy komponent pollingu 3DS2 na dev do 7 maja.",
                    owner="Karolina Wiśniewska",
                    task="Dostarczyć komponent pollingu 3DS2 na dev.",
                    deadline="7 maja",
                    utterance_codes=["U005"],
                    source_spans=[_sample_span("U005")],
                    verification_status="supported",
                ),
            ],
            risks_and_questions=[
                BulletItem(
                    id="b2",
                    text=(
                        "Ryzyko przekroczenia 30-sekundowego timeoutu "
                        "na Nginx przy eksporcie CSV."
                    ),
                    fact_type="risk",
                    utterance_codes=["U002"],
                    source_spans=[_sample_span("U002")],
                    verification_status="supported",
                )
            ],
            other_topics=[],
        )

        m = evaluate_minutes_run(
            doc,
            gold,
            role_id="preset-dev",
            variant="pipeline_hybrid",
            model_label="fast_4gb",
            latency_sec=1.25,
            llm_calls=4,
        )
        assert m.decision_recall == pytest.approx(1.0)
        assert m.decision_precision == pytest.approx(1.0)
        assert m.decision_f1 == pytest.approx(1.0)
        assert m.action_item_recall == pytest.approx(1.0)
        assert m.action_owner_accuracy == pytest.approx(1.0)
        assert m.action_deadline_accuracy == pytest.approx(1.0)
        assert m.risk_recall == pytest.approx(1.0)
        assert m.role_ndcg_at_k == pytest.approx(1.0)
        assert m.grounding_rate == pytest.approx(1.0)
        assert m.hallucination_rate == pytest.approx(0.0)

    def test_partial_match_and_hallucinated_bullets(self) -> None:
        gold = _sample_gold()
        doc = MinutesDocument(
            meeting_title="Test",
            role_name="Software Developer",
            output_language="pl",
            executive_summary="Summary.",
            decisions=[
                BulletItem(
                    id="d1",
                    text="Migracja na Stripe Webhook v3 i polling 3DS2.",
                    fact_type="decision",
                    utterance_codes=["U001"],
                    source_spans=[_sample_span("U001")],
                    verification_status="supported",
                ),
                BulletItem(
                    id="d_halluc",
                    text="Zmyślona decyzja o przeniesieniu biura na Marsa.",
                    fact_type="decision",
                    utterance_codes=[],
                    source_spans=[],
                    verification_status="unsupported",
                ),
            ],
            action_items=[
                ActionItem(
                    id="a1",
                    text="Skonfigurować sandbox Stripe na stagingu.",
                    owner="Wrong Person",
                    task="Skonfigurować sandbox Stripe na stagingu.",
                    deadline="20 grudnia",
                    utterance_codes=["U004"],
                    source_spans=[_sample_span("U004")],
                    verification_status="partial",
                )
            ],
            risks_and_questions=[],
            other_topics=[],
        )

        m = evaluate_minutes_run(
            doc,
            gold,
            role_id="preset-dev",
            variant="baseline_single_prompt",
            model_label="fast_4gb",
            run_metrics={"dropped_unsupported_count": 1},
        )
        assert m.decision_recall == pytest.approx(0.5)
        assert m.decision_precision == pytest.approx(0.5)
        assert m.action_item_recall == pytest.approx(0.5)
        assert m.action_owner_accuracy == pytest.approx(0.0)
        assert m.action_deadline_accuracy == pytest.approx(0.0)
        assert m.risk_recall == pytest.approx(0.0)
        # 1 supported out of 3 visible bullets -> 1/3 grounded
        assert m.grounding_rate == pytest.approx(1.0 / 3.0, abs=1e-3)
        # 1 unsupported visible + 1 dropped out of (3 + 1) = 0.5
        assert m.hallucination_rate == pytest.approx(0.5)
        assert m.dropped_unsupported_count == 1

    def test_role_personalization_lift_positive_vs_flat(self) -> None:
        gold = _sample_gold()
        dev_doc = MinutesDocument(
            meeting_title="Test",
            role_name="Software Developer",
            output_language="pl",
            executive_summary="Dev view.",
            for_you=[
                BulletItem(
                    id="d1",
                    text="Migracja na Stripe Webhook v3 oraz polling 3DS2 co 3 sekundy.",
                    fact_type="decision",
                    source_spans=[_sample_span()],
                    verification_status="supported",
                ),
                BulletItem(
                    id="r1",
                    text="Ryzyko timeoutu na Nginx przy eksporcie CSV.",
                    fact_type="risk",
                    source_spans=[_sample_span()],
                    verification_status="supported",
                ),
            ],
        )
        pm_doc = MinutesDocument(
            meeting_title="Test",
            role_name="Product Manager",
            output_language="pl",
            executive_summary="PM view.",
            for_you=[
                BulletItem(
                    id="p1",
                    text="Odłożenie trybu ciemnego do Q3 na rzecz eksportu CSV dla klientów.",
                    fact_type="decision",
                    source_spans=[_sample_span()],
                    verification_status="supported",
                ),
                BulletItem(
                    id="p2",
                    text="Demo wewnętrzne dla Customer Success w piątek.",
                    fact_type="discussion_point",
                    source_spans=[_sample_span()],
                    verification_status="supported",
                ),
            ],
        )

        # Personalized Dev vs PM -> strong positive cross-role lift
        dev_ndcg = compute_role_ndcg_at_k(dev_doc, gold["role_gold"]["preset-dev"])
        assert dev_ndcg == pytest.approx(1.0)
        personalized_lift = compute_role_personalization_lift(
            dev_doc,
            gold["role_gold"]["preset-dev"],
            contrasting_docs=[pm_doc],
        )
        assert personalized_lift > 0.7

        # Identical flat output for both roles -> zero cross-role lift
        flat_lift = compute_role_personalization_lift(
            pm_doc,
            gold["role_gold"]["preset-dev"],
            contrasting_docs=[pm_doc],
        )
        assert flat_lift == pytest.approx(0.0)

    def test_aggregations_and_ablation_deltas(self) -> None:
        gold = _sample_gold()
        empty_doc = MinutesDocument(
            meeting_title="Test",
            role_name="Dev",
            output_language="pl",
            executive_summary="Empty.",
        )
        r_base = evaluate_minutes_run(
            empty_doc,
            gold,
            role_id="preset-dev",
            variant="baseline_single_prompt",
            model_label="fast_4gb",
            latency_sec=1.0,
        )
        r_hyb = evaluate_minutes_run(
            empty_doc,
            gold,
            role_id="preset-dev",
            variant="pipeline_hybrid",
            model_label="fast_4gb",
            latency_sec=2.5,
        )
        r_hyb.decision_f1 = 0.8
        r_hyb.grounding_rate = 0.9

        by_var = aggregate_by_variant(
            [r_hyb, r_base],
            variant_order=("baseline_single_prompt", "pipeline_hybrid"),
        )
        assert [row["variant"] for row in by_var] == ["baseline_single_prompt", "pipeline_hybrid"]
        deltas = compute_ablation_deltas(by_var)
        assert len(deltas) == 1
        assert deltas[0]["variant"] == "pipeline_hybrid"
        assert deltas[0]["decision_f1"] == pytest.approx(0.8)
        assert deltas[0]["grounding_rate"] == pytest.approx(0.9)
        assert deltas[0]["latency_sec"] == pytest.approx(1.5)

        assert len(aggregate_by_model([r_base, r_hyb])) == 1
        assert aggregate_by_language([r_base, r_hyb])[0]["language"] == "pl"

    def test_stage_latencies_ms_conversion_and_direct_seconds(self) -> None:
        gold = _sample_gold()
        empty_doc = MinutesDocument(
            meeting_title="Test",
            role_name="Dev",
            output_language="pl",
            executive_summary="Empty.",
        )
        m_ms = evaluate_minutes_run(
            empty_doc,
            gold,
            role_id="preset-dev",
            variant="pipeline_hybrid",
            model_label="fast_4gb",
            run_metrics={"stage_latencies_ms": {"chunking": 15.0, "scoring": 250.0}},
        )
        assert m_ms.stage_latencies == {"chunking": 0.015, "scoring": 0.25}

        m_sec = evaluate_minutes_run(
            empty_doc,
            gold,
            role_id="preset-dev",
            variant="pipeline_hybrid",
            model_label="fast_4gb",
            run_metrics={"stage_latencies": {"synthesizing": 1.25}},
        )
        assert m_sec.stage_latencies == {"synthesizing": 1.25}

    async def test_build_llm_client_ollama_and_mock(self) -> None:
        settings = Settings()
        mock_client = build_llm_client(settings, mock=True)
        assert isinstance(mock_client, MockLLMClient)

        ollama_client = build_llm_client(settings, mock=False)
        try:
            assert isinstance(ollama_client, OllamaClient)
            assert ollama_client.base_url == settings.ollama_base_url
            assert ollama_client.default_embedding_model == settings.embedding_model
            assert ollama_client.default_model == settings.get_model_profile().model_name
        finally:
            await ollama_client.aclose()


# ---------------------------------------------------------------------------
# Integration Dry-Run Test: Full CLI Execution in --mock Mode
# ---------------------------------------------------------------------------


class TestEvalRunnerCLI:
    def test_cli_mock_dry_run_across_two_datasets(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "reports"
        exit_code = run_eval_main(
            [
                "--datasets",
                "01_pl_sprint_planning,03_en_product_roadmap",
                "--variants",
                "baseline_single_prompt,pipeline_llm_only,pipeline_hybrid,pipeline_hybrid_deep_scan",
                "--models",
                "fast_4gb",
                "--limit-roles",
                "2",
                "--output-dir",
                str(out_dir),
                "--mock",
            ]
        )
        assert exit_code == 0

        report_md = out_dir / "report.md"
        results_csv = out_dir / "results.csv"
        results_json = out_dir / "results.json"
        assert report_md.exists()
        assert results_csv.exists()
        assert results_json.exists()

        # Verify JSON structure (2 datasets * 2 roles * 4 variants * 1 model = 16 runs)
        data = json.loads(results_json.read_text(encoding="utf-8"))
        assert data["metadata"]["mode"] == "mock"
        assert data["metadata"]["total_runs"] == 16
        assert len(data["runs"]) == 16
        assert all(bool(run["stage_latencies"]) for run in data["runs"])
        assert len(data["by_variant"]) == 4
        assert len(data["ablation_deltas"]) == 3
        assert len(data["by_model"]) == 1
        assert {row["language"] for row in data["by_language"]} == {"pl", "en"}

        # Verify CSV row count & headers
        with results_csv.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 16
        assert "decision_f1" in rows[0]
        assert "role_personalization_lift" in rows[0]
        assert "grounding_rate" in rows[0]

        # Verify Markdown report sections
        md_text = report_md.read_text(encoding="utf-8")
        assert "# Meeting Minutes Evaluation Report" in md_text
        assert "## 1. Variant Comparison (Ablation Study)" in md_text
        assert "## 2. Ablation Deltas vs `baseline_single_prompt`" in md_text
        assert "## 3. Model Comparison" in md_text
        assert "## 4. Per-Language Breakdown" in md_text
        assert "`pipeline_hybrid_deep_scan`" in md_text

    def test_cli_mock_dry_run_with_ami_dir(self, tmp_path: Path) -> None:
        ami_fixture = Path("eval/tests/fixtures/ami/ES2002a")
        out_dir = tmp_path / "ami_reports"
        exit_code = run_eval_main(
            [
                "--datasets",
                "",
                "--ami-dir",
                str(ami_fixture),
                "--variants",
                "baseline_single_prompt,pipeline_hybrid",
                "--models",
                "fast_4gb",
                "--limit-roles",
                "1",
                "--output-dir",
                str(out_dir),
                "--mock",
            ]
        )
        assert exit_code == 0
        data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        assert data["metadata"]["total_runs"] == 2
        assert "ES2002a" in data["metadata"]["datasets"]
        assert (out_dir / "report.md").exists()
        assert (out_dir / "results.csv").exists()
