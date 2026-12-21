"""Unit and integration tests for evaluation harness fixes and calibration."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from backend.app.llm.client import _UNSET, _UnsetType
from backend.app.models.schemas import (
    ActionItem,
    BulletItem,
    MinutesDocument,
    SourceSpan,
    Utterance,
)
from eval.metrics import (
    EMBEDDING_MATCH_THRESHOLD,
    LEXICAL_MATCH_THRESHOLD,
    RunEvalMetrics,
    aggregate_by_language,
    aggregate_by_model,
    aggregate_by_variant,
    compute_ablation_deltas,
    compute_role_ndcg_at_k,
    evaluate_minutes_run,
    semantic_match_score,
)
from eval.run_eval import (
    DEFAULT_VARIANTS,
    CountingLLMClient,
    build_variant_config,
    render_markdown_report,
    write_eval_outputs,
)
from eval.run_eval import main as run_eval_main


class _DummyResponse(BaseModel):
    value: str


class _SpyLLMClient:
    """Fake LLMClient capturing forwarded hardware-tuning kwargs and model sizes."""

    def __init__(self, *, model_sizes: dict[str, float] | None = None) -> None:
        self.chat_json_kwargs: list[dict[str, Any]] = []
        self.chat_text_kwargs: list[dict[str, Any]] = []
        self.embed_kwargs: list[dict[str, Any]] = []
        self._model_sizes = model_sizes or {"qwen3:4b": 2.5, "bge-m3": 1.2}
        self.list_model_sizes_calls = 0

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        schema_model: type[_DummyResponse],
        *,
        temperature: float = 0.1,
        num_ctx: int | None = None,
        num_gpu: int | None | _UnsetType = _UNSET,
        num_thread: int | None = None,
        num_predict: int | None = None,
        model: str | None = None,
        think: bool | None = None,
    ) -> _DummyResponse:
        self.chat_json_kwargs.append(
            {
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_gpu": num_gpu,
                "num_thread": num_thread,
                "num_predict": num_predict,
                "model": model,
                "think": think,
            }
        )
        return schema_model(value="ok")

    async def chat_text(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        num_ctx: int | None = None,
        num_gpu: int | None | _UnsetType = _UNSET,
        num_thread: int | None = None,
        num_predict: int | None = None,
        model: str | None = None,
        think: bool | None = None,
    ) -> str:
        self.chat_text_kwargs.append(
            {
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_gpu": num_gpu,
                "num_thread": num_thread,
                "num_predict": num_predict,
                "model": model,
                "think": think,
            }
        )
        return "ok"

    async def embed_batch(
        self,
        texts: list[str],
        *,
        model: str | None = None,
        num_gpu: int | None | _UnsetType = _UNSET,
    ) -> list[list[float]]:
        self.embed_kwargs.append({"model": model, "num_gpu": num_gpu, "count": len(texts)})
        return [[1.0, 0.0] for _ in texts]

    async def health_check(self) -> bool:
        return True

    async def list_models(self) -> list[str]:
        return list(self._model_sizes.keys())

    async def list_model_sizes(self) -> dict[str, float]:
        self.list_model_sizes_calls += 1
        return dict(self._model_sizes)


class _MinimalInnerClient:
    """Client without optional list_model_sizes() method."""

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        schema_model: type[_DummyResponse],
        *,
        temperature: float = 0.1,
        num_ctx: int | None = None,
        model: str | None = None,
        think: bool | None = None,
        num_predict: int | None = None,
    ) -> _DummyResponse:
        return schema_model(value="minimal")

    async def chat_text(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        num_ctx: int | None = None,
        model: str | None = None,
        think: bool | None = None,
        num_predict: int | None = None,
    ) -> str:
        return "minimal"

    async def embed_batch(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        return [[1.0] for _ in texts]

    async def health_check(self) -> bool:
        return True

    async def list_models(self) -> list[str]:
        return []


def _unit_pair_with_cosine(cos_val: float) -> tuple[list[float], list[float]]:
    """Return two 2D unit vectors whose exact cosine similarity equals ``cos_val``."""
    sin_val = (1.0 - cos_val * cos_val) ** 0.5
    return [1.0, 0.0], [cos_val, sin_val]


def _sample_span(code: str = "U001") -> SourceSpan:
    return SourceSpan(
        utterance_code=code,
        speaker="Anna",
        start_sec=10.0,
        end_sec=15.0,
        start_char=0,
        end_char=30,
        quote="Sample quote",
    )


def _sample_gold() -> dict[str, Any]:
    return {
        "meeting_id": "m_eval",
        "title": "Polish Planning",
        "language": "pl",
        "transcript_file": "transcript.txt",
        "glossary_terms": [],
        "gold_decisions": [
            {
                "id": "D1",
                "text": "Uruchomienie płatności wielowalutowych EUR/USD 15 lutego.",
                "keywords": ["EUR/USD", "15 lutego", "wielowalutowych"],
                "speaker": "Anna",
            }
        ],
        "gold_action_items": [
            {
                "id": "A1",
                "owner": "Dawid",
                "task": "Naprawić kolejkę RabbitMQ i dodać klucz idempotencji.",
                "deadline": "do piątku",
                "keywords": ["RabbitMQ", "idempotencji"],
            }
        ],
        "gold_risks": [
            {
                "id": "R1",
                "text": "Ryzyko odrzucenia obniżenia SLA do 99.9% przez klienta.",
                "keywords": ["SLA", "99.9%"],
            }
        ],
        "role_gold": {
            "preset-dev": {
                "must_surface": [
                    "Naprawić kolejkę RabbitMQ i dodać klucz idempotencji.",
                ],
                "low_priority": [
                    "Kampania marketingowa w Q4.",
                ],
            },
            "preset-sales": {
                "must_surface": [
                    "Uruchomienie płatności wielowalutowych EUR/USD 15 lutego.",
                ],
                "low_priority": [
                    "Refaktoryzacja kolejki RabbitMQ.",
                ],
            },
        },
    }


class TestCountingLLMClientPassthrough:
    async def test_forwards_num_thread_num_gpu_and_list_model_sizes(self) -> None:
        spy = _SpyLLMClient(model_sizes={"qwen3:4b": 2.5, "qwen3:8b": 5.2})
        wrapper = CountingLLMClient(spy)  # type: ignore[arg-type]

        # Explicit hardware overrides forwarded accurately
        res = await wrapper.chat_json(
            [{"role": "user", "content": "hi"}],
            _DummyResponse,
            temperature=0.05,
            num_ctx=4096,
            num_gpu=99,
            num_thread=6,
            num_predict=1024,
            model="qwen3:4b",
            think=False,
        )
        assert res.value == "ok"
        assert spy.chat_json_kwargs[-1]["num_gpu"] == 99
        assert spy.chat_json_kwargs[-1]["num_thread"] == 6
        assert spy.chat_json_kwargs[-1]["num_ctx"] == 4096
        assert spy.chat_json_kwargs[-1]["num_predict"] == 1024
        assert spy.chat_json_kwargs[-1]["think"] is False

        # Omitted num_gpu preserves _UNSET sentinel instead of overwriting with None
        await wrapper.chat_json([{"role": "user", "content": "hi"}], _DummyResponse)
        assert isinstance(spy.chat_json_kwargs[-1]["num_gpu"], _UnsetType)
        assert spy.chat_json_kwargs[-1]["num_thread"] is None

        # Explicit num_gpu=None is distinguished from _UNSET and forwarded
        await wrapper.chat_json(
            [{"role": "user", "content": "hi"}],
            _DummyResponse,
            num_gpu=None,
            num_thread=8,
        )
        assert spy.chat_json_kwargs[-1]["num_gpu"] is None
        assert spy.chat_json_kwargs[-1]["num_thread"] == 8

        # chat_text forwards num_gpu and num_thread
        text = await wrapper.chat_text(
            [{"role": "user", "content": "hello"}],
            num_gpu=0,
            num_thread=4,
            num_ctx=3072,
        )
        assert text == "ok"
        assert spy.chat_text_kwargs[-1]["num_gpu"] == 0
        assert spy.chat_text_kwargs[-1]["num_thread"] == 4

        # embed_batch forwards explicit num_gpu=0 and leaves omitted as _UNSET
        vecs_explicit = await wrapper.embed_batch(["a", "b"], model="bge-m3", num_gpu=0)
        assert len(vecs_explicit) == 2
        assert spy.embed_kwargs[-1]["num_gpu"] == 0

        await wrapper.embed_batch(["c"], model="bge-m3")
        assert isinstance(spy.embed_kwargs[-1]["num_gpu"], _UnsetType)

        # list_model_sizes forwarded cleanly
        sizes = await wrapper.list_model_sizes()
        assert sizes == {"qwen3:4b": 2.5, "qwen3:8b": 5.2}
        assert spy.list_model_sizes_calls == 1

        # Counters tracked & reset cleanly
        assert wrapper.chat_calls == 4
        assert wrapper.chat_json_calls == 3
        assert wrapper.chat_text_calls == 1
        assert wrapper.embed_calls == 2

        wrapper.reset_counters()
        assert wrapper.chat_calls == 0
        assert wrapper.chat_json_calls == 0
        assert wrapper.chat_text_calls == 0
        assert wrapper.embed_calls == 0

    async def test_list_model_sizes_fallback_when_inner_lacks_method(self) -> None:
        wrapper = CountingLLMClient(_MinimalInnerClient())  # type: ignore[arg-type]
        assert await wrapper.list_model_sizes() == {}
        res = await wrapper.chat_json(
            [{"role": "user", "content": "x"}],
            _DummyResponse,
            num_gpu=0,
            num_thread=4,
        )
        assert res.value == "minimal"
        vecs = await wrapper.embed_batch(["x"], num_gpu=0)
        assert vecs == [[1.0]]


class TestPipelineFastVariant:
    def test_pipeline_fast_in_default_variants_and_config(self) -> None:
        assert "pipeline_fast" in DEFAULT_VARIANTS

        cfg = build_variant_config("pipeline_fast", "fast_4gb", strict_verification=True)
        assert cfg.mode == "pipeline"
        assert cfg.fast_synthesis is True
        assert cfg.enable_embeddings is True
        assert cfg.enable_llm_scoring is False
        assert cfg.enable_llm_verification is False
        assert cfg.enable_deep_scan is False
        assert cfg.strict_verification is True
        assert cfg.model_profile == "fast_4gb"
        assert cfg.model_name is None

    def test_pipeline_fast_cli_mock_dry_run(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "fast_report"
        exit_code = run_eval_main(
            [
                "--datasets",
                "01_pl_sprint_planning",
                "--variants",
                "baseline_single_prompt,pipeline_fast",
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
        assert [row["variant"] for row in data["by_variant"]] == [
            "baseline_single_prompt",
            "pipeline_fast",
        ]
        md_text = (out_dir / "report.md").read_text(encoding="utf-8")
        assert "`pipeline_fast`" in md_text


class TestCalibratedMetricsAndFairScoring:
    def test_calibrated_cosine_threshold_rejects_unrelated_and_accepts_paraphrase(self) -> None:
        assert EMBEDDING_MATCH_THRESHOLD == pytest.approx(0.68)
        assert LEXICAL_MATCH_THRESHOLD == pytest.approx(0.35)

        pred_text = "Zamówiliśmy kawę i kanapki na piątkowy obiad biurowy."
        gold_text = "Uruchomienie płatności wielowalutowych EUR/USD 15 lutego."

        # Unrelated Polish pair at typical bge-m3 anisotropy cosine (0.45) must be rejected
        v_a, v_b_45 = _unit_pair_with_cosine(0.45)
        score_45 = semantic_match_score(
            pred_text,
            gold_text,
            pred_embedding=v_a,
            gold_embedding=v_b_45,
        )
        assert score_45 < LEXICAL_MATCH_THRESHOLD

        # Still rejected just below the 0.68 floor
        _, v_b_67 = _unit_pair_with_cosine(0.67)
        score_67 = semantic_match_score(
            pred_text,
            gold_text,
            pred_embedding=v_a,
            gold_embedding=v_b_67,
        )
        assert score_67 < LEXICAL_MATCH_THRESHOLD

        # Accepted at and above 0.68 even with zero lexical overlap
        _, v_b_68 = _unit_pair_with_cosine(0.68)
        score_68 = semantic_match_score(
            pred_text,
            gold_text,
            pred_embedding=v_a,
            gold_embedding=v_b_68,
        )
        assert score_68 >= 0.68

        # NDCG@K must NOT reward an unrelated bullet at cos=0.45
        gold = _sample_gold()
        unrelated_doc = MinutesDocument(
            meeting_title="Polish Planning",
            role_name="Software Developer",
            output_language="pl",
            executive_summary="Summary.",
            for_you=[
                BulletItem(
                    id="b1",
                    text=pred_text,
                    fact_type="discussion_point",
                    utterance_codes=["U001"],
                    source_spans=[_sample_span("U001")],
                    verification_status="supported",
                )
            ],
        )
        target_must = gold["role_gold"]["preset-dev"]["must_surface"][0]
        ndcg_45 = compute_role_ndcg_at_k(
            unrelated_doc,
            gold["role_gold"]["preset-dev"],
            embeddings={pred_text: v_a, target_must: v_b_45},
        )
        assert ndcg_45 == pytest.approx(0.0)

        ndcg_72 = compute_role_ndcg_at_k(
            unrelated_doc,
            gold["role_gold"]["preset-dev"],
            embeddings={pred_text: v_a, target_must: _unit_pair_with_cosine(0.72)[1]},
        )
        assert ndcg_72 == pytest.approx(1.0)

    def test_lexical_fallback_retains_035_threshold_without_embeddings(self) -> None:
        score = semantic_match_score(
            "Płatności wielowalutowych EUR/USD zaplanowano na 15 lutego.",
            "Uruchomienie płatności wielowalutowych EUR/USD 15 lutego.",
            keywords=["EUR/USD", "15 lutego", "wielowalutowych"],
        )
        assert score >= LEXICAL_MATCH_THRESHOLD

    def test_eligible_zero_returns_none_and_excluded_from_means_and_reports(
        self, tmp_path: Path
    ) -> None:
        gold = _sample_gold()

        # Run 1: no matched action items -> eligible == 0 -> None
        empty_doc = MinutesDocument(
            meeting_title="Polish Planning",
            role_name="Software Developer",
            output_language="pl",
            executive_summary="Empty.",
        )
        run_no_actions = evaluate_minutes_run(
            empty_doc,
            gold,
            role_id="preset-dev",
            variant="pipeline_fast",
            model_label="fast_4gb",
        )
        assert run_no_actions.action_owner_accuracy is None
        assert run_no_actions.action_deadline_accuracy is None

        # Run 2: matched action item with correct owner & deadline -> 1.0
        good_doc = MinutesDocument(
            meeting_title="Polish Planning",
            role_name="Software Developer",
            output_language="pl",
            executive_summary="Done.",
            action_items=[
                ActionItem(
                    id="a1",
                    text="Dawid naprawi kolejkę RabbitMQ i doda klucz idempotencji do piątku.",
                    owner="Dawid",
                    task="Naprawić kolejkę RabbitMQ i dodać klucz idempotencji.",
                    deadline="do piątku",
                    utterance_codes=["U001"],
                    source_spans=[_sample_span("U001")],
                    verification_status="supported",
                )
            ],
        )
        run_with_action = evaluate_minutes_run(
            good_doc,
            gold,
            role_id="preset-dev",
            variant="pipeline_fast",
            model_label="fast_4gb",
        )
        assert run_with_action.action_owner_accuracy == pytest.approx(1.0)
        assert run_with_action.action_deadline_accuracy == pytest.approx(1.0)

        # Aggregate mean excludes the None run (mean = 1.0, NOT 0.5)
        by_var = aggregate_by_variant([run_no_actions, run_with_action])
        assert by_var[0]["action_owner_accuracy"] == pytest.approx(1.0)
        assert by_var[0]["action_deadline_accuracy"] == pytest.approx(1.0)

        # When ALL runs in a group are None, aggregate is None -> Markdown shows '—', CSV shows ''
        only_none_agg = aggregate_by_variant([run_no_actions])
        assert only_none_agg[0]["action_owner_accuracy"] is None
        assert only_none_agg[0]["action_deadline_accuracy"] is None
        assert aggregate_by_model([run_no_actions])[0]["action_owner_accuracy"] is None
        assert aggregate_by_language([run_no_actions])[0]["action_deadline_accuracy"] is None

        payload = {
            "metadata": {
                "generated_at_utc": "2026-01-01T00:00:00+00:00",
                "mode": "mock",
                "datasets": ["m_eval"],
                "variants": ["pipeline_fast"],
                "models": ["fast_4gb"],
                "strict_verification": False,
                "eval_embeddings_used": False,
                "total_runs": 1,
            },
            "by_variant": only_none_agg,
            "ablation_deltas": [],
            "by_model": aggregate_by_model([run_no_actions]),
            "by_language": aggregate_by_language([run_no_actions]),
            "runs": [run_no_actions.to_dict()],
        }
        md = render_markdown_report(payload)
        assert "| — | — |" in md

        paths = write_eval_outputs(payload, tmp_path / "none_out")
        with paths["results_csv"].open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert rows[0]["action_owner_accuracy"] == ""
        assert rows[0]["action_deadline_accuracy"] == ""

    def test_role_aware_risk_recall_eligible_excludes_sales_preset(self) -> None:
        gold = _sample_gold()
        no_risks_doc = MinutesDocument(
            meeting_title="Polish Planning",
            role_name="Sprzedaż / Account Manager",
            output_language="pl",
            executive_summary="Sales summary.",
        )
        sales_run = evaluate_minutes_run(
            no_risks_doc,
            gold,
            role_id="preset-sales",
            variant="pipeline_hybrid",
            model_label="fast_4gb",
        )
        assert sales_run.risk_recall == pytest.approx(0.0)
        assert sales_run.risk_recall_eligible is None

        risk_doc = MinutesDocument(
            meeting_title="Polish Planning",
            role_name="Software Developer",
            output_language="pl",
            executive_summary="Dev summary.",
            risks_and_questions=[
                BulletItem(
                    id="r1",
                    text="Ryzyko odrzucenia obniżenia SLA do 99.9% przez klienta.",
                    fact_type="risk",
                    utterance_codes=["U001"],
                    source_spans=[_sample_span("U001")],
                    verification_status="supported",
                )
            ],
        )
        dev_run = evaluate_minutes_run(
            risk_doc,
            gold,
            role_id="preset-dev",
            variant="pipeline_hybrid",
            model_label="fast_4gb",
        )
        assert dev_run.risk_recall == pytest.approx(1.0)
        assert dev_run.risk_recall_eligible == pytest.approx(1.0)

        agg = aggregate_by_variant([sales_run, dev_run])[0]
        assert agg["risk_recall"] == pytest.approx(0.5)
        assert agg["risk_recall_eligible"] == pytest.approx(1.0)

        # Ablation deltas handle None safely when baseline has no risk-eligible roles
        base_sales = RunEvalMetrics(
            meeting_id="m_eval",
            language="pl",
            role_id="preset-sales",
            variant="baseline_single_prompt",
            model_label="fast_4gb",
            risk_recall=0.0,
            risk_recall_eligible=None,
        )
        deltas = compute_ablation_deltas(
            aggregate_by_variant([base_sales, sales_run, dev_run]),
        )
        assert deltas[0]["risk_recall_eligible"] is None

    def test_stage1_deterministic_grounding_parity_for_unverified_doc(self) -> None:
        gold = _sample_gold()
        utterances = [
            Utterance(
                utterance_code="U001",
                seq_index=0,
                speaker="Anna",
                start_sec=60.0,
                end_sec=70.0,
                start_char=0,
                end_char=64,
                text="Uruchamiamy płatności wielowalutowe EUR/USD 15 lutego.",
            )
        ]
        unverified_doc = MinutesDocument(
            meeting_title="Polish Planning",
            role_name="Software Developer",
            output_language="pl",
            executive_summary="Summary.",
            decisions=[
                BulletItem(
                    id="d1",
                    text="Uruchomienie płatności wielowalutowych EUR/USD 15 lutego.",
                    fact_type="decision",
                    utterance_codes=["U001"],
                    source_spans=[],
                    verification_status="unverified",
                ),
                BulletItem(
                    id="d2",
                    text="Zmyślona decyzja bez cytowania.",
                    fact_type="decision",
                    utterance_codes=["U999"],
                    source_spans=[],
                    verification_status="unverified",
                ),
            ],
        )
        metrics = evaluate_minutes_run(
            unverified_doc,
            gold,
            role_id="preset-dev",
            variant="baseline_single_prompt",
            model_label="fast_4gb",
            utterances=utterances,
        )
        assert metrics.grounding_rate == pytest.approx(0.5)
        assert metrics.hallucination_rate == pytest.approx(0.5)
