"""CLI evaluation harness for running ablations, baselines, and model benchmarks."""

from __future__ import annotations

import argparse
import asyncio
import csv
import inspect
import json
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from backend.app.config import DEFAULT_MODEL_PROFILE, MODEL_PROFILES, Settings
from backend.app.db import (
    Database,
    GlossaryRepository,
    MeetingRepository,
    MinutesRunRepository,
    RoleRepository,
)
from backend.app.llm import LLMClient, MockLLMClient, OllamaClient
from backend.app.llm.client import _UNSET, _UnsetType, accepts_kwarg
from backend.app.models.schemas import (
    GlossaryTermCreate,
    MinutesDocument,
    PipelineConfig,
    Utterance,
)
from backend.app.parsers import parse_transcript
from eval import DATASETS_DIR, load_dataset, load_manifest
from eval.adapters.ami import import_ami_directory, load_ami_meeting
from eval.metrics import (
    RunEvalMetrics,
    aggregate_by_language,
    aggregate_by_model,
    aggregate_by_variant,
    compute_ablation_deltas,
    evaluate_minutes_run,
    update_cross_role_lifts,
)

T = TypeVar("T", bound=BaseModel)

DEFAULT_VARIANTS: tuple[str, ...] = (
    "baseline_single_prompt",
    "pipeline_fast",
    "pipeline_llm_only",
    "pipeline_hybrid",
    "pipeline_hybrid_deep_scan",
)

CSV_FIELDNAMES: tuple[str, ...] = (
    "meeting_id",
    "language",
    "role_id",
    "variant",
    "model_label",
    "decision_recall",
    "decision_precision",
    "decision_f1",
    "action_item_recall",
    "action_owner_accuracy",
    "action_deadline_accuracy",
    "risk_recall",
    "risk_recall_eligible",
    "role_ndcg_at_k",
    "role_personalization_lift",
    "grounding_rate",
    "hallucination_rate",
    "dropped_unsupported_count",
    "total_bullets",
    "latency_sec",
    "llm_calls",
    "embed_calls",
)


@dataclass(frozen=True)
class EvalDatasetCase:
    """Loaded evaluation case ready for execution."""

    meeting_id: str
    title: str
    language: str
    filename: str
    transcript_bytes: bytes
    gold: dict[str, Any]
    roles: list[str]


class CountingLLMClient:
    """Transparent LLMClient wrapper tracking chat and embedding call counts."""

    def __init__(self, inner: LLMClient) -> None:
        self._inner = inner
        self.chat_calls: int = 0
        self.chat_json_calls: int = 0
        self.chat_text_calls: int = 0
        self.embed_calls: int = 0

    def reset_counters(self) -> None:
        self.chat_calls = 0
        self.chat_json_calls = 0
        self.chat_text_calls = 0
        self.embed_calls = 0

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        schema_model: type[T],
        *,
        temperature: float = 0.1,
        num_ctx: int | None = None,
        num_gpu: int | None | _UnsetType = _UNSET,
        num_thread: int | None = None,
        num_predict: int | None = None,
        model: str | None = None,
        think: bool | None = None,
    ) -> T:
        self.chat_calls += 1
        self.chat_json_calls += 1
        kwargs: dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "model": model,
            "think": think,
            "num_predict": num_predict,
        }
        if not isinstance(num_gpu, _UnsetType) and accepts_kwarg(
            self._inner.chat_json, "num_gpu"
        ):
            kwargs["num_gpu"] = num_gpu
        if num_thread is not None and accepts_kwarg(self._inner.chat_json, "num_thread"):
            kwargs["num_thread"] = num_thread
        return await self._inner.chat_json(messages, schema_model, **kwargs)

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
        self.chat_calls += 1
        self.chat_text_calls += 1
        kwargs: dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "model": model,
            "think": think,
            "num_predict": num_predict,
        }
        if not isinstance(num_gpu, _UnsetType) and accepts_kwarg(
            self._inner.chat_text, "num_gpu"
        ):
            kwargs["num_gpu"] = num_gpu
        if num_thread is not None and accepts_kwarg(self._inner.chat_text, "num_thread"):
            kwargs["num_thread"] = num_thread
        return await self._inner.chat_text(messages, **kwargs)

    async def embed_batch(
        self,
        texts: list[str],
        *,
        model: str | None = None,
        num_gpu: int | None | _UnsetType = _UNSET,
    ) -> list[list[float]]:
        self.embed_calls += 1
        if not isinstance(num_gpu, _UnsetType) and accepts_kwarg(
            self._inner.embed_batch, "num_gpu"
        ):
            return await self._inner.embed_batch(texts, model=model, num_gpu=num_gpu)
        return await self._inner.embed_batch(texts, model=model)

    async def health_check(self) -> bool:
        return await self._inner.health_check()

    async def list_models(self) -> list[str]:
        return await self._inner.list_models()

    async def list_model_sizes(self) -> dict[str, float]:
        list_sizes = getattr(self._inner, "list_model_sizes", None)
        if callable(list_sizes):
            return await list_sizes()
        return {}


def build_variant_config(
    variant: str,
    model_spec: str,
    *,
    strict_verification: bool = False,
) -> PipelineConfig:
    """Build a ``PipelineConfig`` for a named ablation variant and model profile/tag."""
    if model_spec in MODEL_PROFILES:
        model_profile = model_spec
        model_name = None
    else:
        model_profile = DEFAULT_MODEL_PROFILE
        model_name = model_spec

    if variant == "baseline_single_prompt":
        return PipelineConfig(
            model_profile=model_profile,
            model_name=model_name,
            output_language="auto",
            enable_deep_scan=False,
            enable_llm_verification=False,
            strict_verification=strict_verification,
            enable_llm_scoring=False,
            enable_embeddings=False,
            force_reextract=False,
            mode="baseline",
        )
    if variant == "pipeline_fast":
        return PipelineConfig(
            model_profile=model_profile,
            model_name=model_name,
            output_language="auto",
            enable_deep_scan=False,
            enable_llm_verification=False,
            strict_verification=strict_verification,
            enable_llm_scoring=False,
            enable_embeddings=True,
            fast_synthesis=True,
            force_reextract=False,
            mode="pipeline",
        )
    if variant == "pipeline_llm_only":
        return PipelineConfig(
            model_profile=model_profile,
            model_name=model_name,
            output_language="auto",
            enable_deep_scan=False,
            enable_llm_verification=True,
            strict_verification=strict_verification,
            enable_llm_scoring=True,
            enable_embeddings=False,
            force_reextract=False,
            mode="pipeline",
        )
    if variant == "pipeline_hybrid":
        return PipelineConfig(
            model_profile=model_profile,
            model_name=model_name,
            output_language="auto",
            enable_deep_scan=False,
            enable_llm_verification=True,
            strict_verification=strict_verification,
            enable_llm_scoring=True,
            enable_embeddings=True,
            force_reextract=False,
            mode="pipeline",
        )
    if variant == "pipeline_hybrid_deep_scan":
        return PipelineConfig(
            model_profile=model_profile,
            model_name=model_name,
            output_language="auto",
            enable_deep_scan=True,
            enable_llm_verification=True,
            strict_verification=strict_verification,
            enable_llm_scoring=True,
            enable_embeddings=True,
            force_reextract=False,
            mode="pipeline",
        )
    raise ValueError(
        f"Unknown evaluation variant {variant!r}; expected one of {list(DEFAULT_VARIANTS)}"
    )


def _load_cases_from_dir(root_dir: Path) -> list[EvalDatasetCase]:
    cases: list[EvalDatasetCase] = []
    manifest_file = root_dir / "manifest.json"
    if manifest_file.exists():
        manifest = load_manifest(manifest_file)
        for entry in manifest.get("datasets", []):
            mid = str(entry["meeting_id"])
            text, gold = load_dataset(mid, datasets_dir=root_dir)
            roles = list(entry.get("roles") or gold.get("role_gold", {}).keys())
            cases.append(
                EvalDatasetCase(
                    meeting_id=mid,
                    title=str(gold.get("title") or entry.get("title") or mid),
                    language=str(gold.get("language") or entry.get("language") or "en"),
                    filename=str(gold.get("transcript_file") or "transcript.txt"),
                    transcript_bytes=text.encode("utf-8"),
                    gold=gold,
                    roles=roles,
                )
            )
        return cases

    if (root_dir / "gold.json").exists():
        gold = json.loads((root_dir / "gold.json").read_text(encoding="utf-8"))
        tfile = str(gold.get("transcript_file") or "transcript.txt")
        text = (root_dir / tfile).read_text(encoding="utf-8")
        cases.append(
            EvalDatasetCase(
                meeting_id=str(gold.get("meeting_id") or root_dir.name),
                title=str(gold.get("title") or root_dir.name),
                language=str(gold.get("language") or "en"),
                filename=tfile,
                transcript_bytes=text.encode("utf-8"),
                gold=gold,
                roles=list(gold.get("role_gold", {}).keys()),
            )
        )
        return cases

    for child in sorted(root_dir.iterdir()):
        if child.is_dir() and (child / "gold.json").exists():
            cases.extend(_load_cases_from_dir(child))
    return cases


def resolve_eval_cases(
    datasets_arg: str | None = "eval/datasets",
    ami_dir: Path | None = None,
) -> list[EvalDatasetCase]:
    """Resolve curated dataset cases and optional AMI Meeting Corpus cases."""
    cases: list[EvalDatasetCase] = []

    if datasets_arg:
        raw = datasets_arg.strip()
        if raw.lower() == "all":
            cases.extend(_load_cases_from_dir(DATASETS_DIR))
        else:
            candidate_path = Path(raw)
            if candidate_path.exists() and candidate_path.is_dir():
                cases.extend(_load_cases_from_dir(candidate_path))
            else:
                # Comma-separated list of case IDs or paths
                for item in [part.strip() for part in raw.split(",") if part.strip()]:
                    item_path = Path(item)
                    if item_path.exists() and item_path.is_dir():
                        cases.extend(_load_cases_from_dir(item_path))
                    else:
                        text, gold = load_dataset(item, datasets_dir=DATASETS_DIR)
                        cases.append(
                            EvalDatasetCase(
                                meeting_id=str(gold.get("meeting_id") or item),
                                title=str(gold.get("title") or item),
                                language=str(gold.get("language") or "en"),
                                filename=str(gold.get("transcript_file") or "transcript.txt"),
                                transcript_bytes=text.encode("utf-8"),
                                gold=gold,
                                roles=list(gold.get("role_gold", {}).keys()),
                            )
                        )

    if ami_dir is not None:
        ami_path = Path(ami_dir)
        if not ami_path.exists():
            raise FileNotFoundError(f"AMI directory/file not found: {ami_path}")
        if ami_path.is_file():
            transcript_text, gold = load_ami_meeting(ami_path)
            cases.append(
                EvalDatasetCase(
                    meeting_id=str(gold["meeting_id"]),
                    title=str(gold["title"]),
                    language=str(gold.get("language") or "en"),
                    filename=str(gold.get("transcript_file") or "transcript.txt"),
                    transcript_bytes=transcript_text.encode("utf-8"),
                    gold=gold,
                    roles=list(gold.get("role_gold", {}).keys()),
                )
            )
        else:
            with tempfile.TemporaryDirectory(prefix="eval_ami_") as tmp_ami:
                out_root = Path(tmp_ami)
                import_ami_directory(ami_path, out_root)
                cases.extend(_load_cases_from_dir(out_root))

    if not cases:
        raise ValueError("No evaluation datasets resolved. Check --datasets or --ami-dir.")
    return cases


def _instantiate_orchestrator(
    db: Database,
    llm: LLMClient,
    settings: Settings,
) -> Any:
    """Instantiate ``PipelineOrchestrator`` adapting to repository/db constructor style."""
    from backend.app.pipeline.orchestrator import PipelineOrchestrator

    sig = inspect.signature(PipelineOrchestrator.__init__)
    params = list(sig.parameters.keys())[1:]  # skip self

    if "db" in params:
        return PipelineOrchestrator(db=db, llm=llm, settings=settings)

    # Support either unified repo wrapper or separate repositories
    if "meeting_repo" in params:
        kwargs: dict[str, Any] = {
            "meeting_repo": MeetingRepository(db),
            "role_repo": RoleRepository(db),
            "glossary_repo": GlossaryRepository(db),
            "run_repo": MinutesRunRepository(db),
            "llm": llm,
            "settings": settings,
        }
        filtered = {k: v for k, v in kwargs.items() if k in params}
        return PipelineOrchestrator(**filtered)

    # Fallback: positional (db_or_repo, llm, settings)
    return PipelineOrchestrator(db, llm, settings)  # type: ignore[arg-type]


async def _collect_scoring_embeddings(
    docs_by_key: dict[tuple[str, str, str, str], MinutesDocument],
    cases: Sequence[EvalDatasetCase],
    llm: LLMClient,
    embed_model: str,
) -> dict[str, list[float]]:
    """Batch-embed unique gold and predicted texts for semantic evaluation matching."""
    unique_texts: list[str] = []
    seen: set[str] = set()

    def _add(text: str) -> None:
        cleaned = text.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            unique_texts.append(cleaned)

    for case in cases:
        gold = case.gold
        for d in gold.get("gold_decisions", []):
            _add(str(d.get("text", "")))
        for a in gold.get("gold_action_items", []):
            _add(str(a.get("task", "")))
        for r in gold.get("gold_risks", []):
            _add(str(r.get("text", "")))
        for role_entry in (gold.get("role_gold") or {}).values():
            for s in role_entry.get("must_surface", []):
                _add(str(s))
            for s in role_entry.get("low_priority", []):
                _add(str(s))

    for doc in docs_by_key.values():
        for b in [
            *doc.for_you,
            *doc.decisions,
            *doc.risks_and_questions,
            *doc.other_topics,
        ]:
            _add(b.text)
        for act in doc.action_items:
            _add(f"{act.task} {act.text}".strip() if act.task else act.text)
            _add(act.text)

    if not unique_texts:
        return {}

    try:
        vectors = await llm.embed_batch(unique_texts, model=embed_model)
    except Exception:
        return {}

    if len(vectors) != len(unique_texts):
        return {}
    return dict(zip(unique_texts, vectors, strict=True))


def build_llm_client(settings: Settings, *, mock: bool = False) -> LLMClient:
    """Create either ``MockLLMClient`` or a local loopback ``OllamaClient`` from *settings*."""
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


async def run_evaluation(
    cases: Sequence[EvalDatasetCase],
    *,
    variants: Sequence[str] = DEFAULT_VARIANTS,
    models: Sequence[str] = (DEFAULT_MODEL_PROFILE,),
    mock: bool = False,
    limit_roles: int | None = None,
    strict_verification: bool = False,
    use_eval_embeddings: bool = True,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute the evaluation matrix across datasets, roles, variants, and models."""
    resolved_settings = settings or Settings()
    raw_llm: LLMClient = build_llm_client(resolved_settings, mock=mock)
    counting_llm = CountingLLMClient(raw_llm)

    raw_runs: list[
        tuple[
            EvalDatasetCase,
            str,
            list[str] | None,
            list[Utterance],
            str,
            str,
            MinutesDocument,
            dict[str, Any],
            float,
            int,
            int,
        ]
    ] = []
    docs_by_key: dict[tuple[str, str, str, str], MinutesDocument] = {}
    gold_by_meeting: dict[str, dict[str, Any]] = {c.meeting_id: c.gold for c in cases}

    try:
        for model_spec in models:
            for variant in variants:
                # Isolated SQLite DB per (variant, model) keeps ablations fair while preserving
                # realistic base-fact caching across roles of the same meeting.
                with tempfile.TemporaryDirectory(prefix=f"eval_{variant}_") as tmp_dir:
                    db_path = Path(tmp_dir) / "eval.db"
                    db = Database(db_path)
                    db.init_db(seed_presets=True)
                    meeting_repo = MeetingRepository(db)
                    role_repo = RoleRepository(db)
                    orchestrator = _instantiate_orchestrator(
                        db, counting_llm, resolved_settings
                    )

                    config = build_variant_config(
                        variant,
                        model_spec,
                        strict_verification=strict_verification,
                    )

                    for case in cases:
                        parsed = parse_transcript(
                            case.transcript_bytes, filename=case.filename
                        )
                        adhoc_glossary = [
                            GlossaryTermCreate(
                                term=str(g["term"]),
                                expansion=str(g["expansion"]),
                                category="eval",
                            )
                            for g in case.gold.get("glossary_terms", [])
                            if g.get("term") and g.get("expansion")
                        ]
                        meeting = meeting_repo.create_meeting(
                            title=case.title,
                            parsed=parsed,
                            source_filename=case.filename,
                            adhoc_glossary=adhoc_glossary,
                        )

                        roles_to_run = list(case.roles)
                        if limit_roles is not None and limit_roles > 0:
                            roles_to_run = roles_to_run[:limit_roles]

                        for role_id in roles_to_run:
                            role_profile = role_repo.get_role(role_id)
                            role_always_include = (
                                list(role_profile.always_include)
                                if role_profile is not None
                                else None
                            )
                            counting_llm.reset_counters()
                            t0 = time.perf_counter()
                            run_detail = await orchestrator.run_meeting_minutes(
                                meeting_id=meeting.id,
                                role_profile_id=role_id,
                                config=config,
                            )
                            elapsed = time.perf_counter() - t0
                            doc = run_detail.generated_minutes
                            docs_by_key[
                                (case.meeting_id, role_id, variant, model_spec)
                            ] = doc
                            raw_runs.append(
                                (
                                    case,
                                    role_id,
                                    role_always_include,
                                    list(meeting.utterances),
                                    variant,
                                    model_spec,
                                    doc,
                                    dict(run_detail.metrics or {}),
                                    elapsed,
                                    counting_llm.chat_calls,
                                    counting_llm.embed_calls,
                                )
                            )

        scoring_embeddings: dict[str, list[float]] | None = None
        if use_eval_embeddings:
            scoring_embeddings = await _collect_scoring_embeddings(
                docs_by_key,
                cases,
                raw_llm,
                resolved_settings.embedding_model,
            )
            if not scoring_embeddings:
                scoring_embeddings = None
    finally:
        if isinstance(raw_llm, OllamaClient):
            await raw_llm.aclose()

    results: list[RunEvalMetrics] = []
    for (
        case,
        role_id,
        role_always_include,
        utterances,
        variant,
        model_spec,
        doc,
        run_metrics,
        elapsed,
        chat_calls,
        embed_calls,
    ) in raw_runs:
        eval_row = evaluate_minutes_run(
            doc,
            case.gold,
            role_id=role_id,
            variant=variant,
            model_label=model_spec,
            run_metrics=run_metrics,
            latency_sec=elapsed,
            llm_calls=chat_calls,
            embed_calls=embed_calls,
            embeddings=scoring_embeddings,
            role_always_include=role_always_include,
            utterances=utterances,
        )
        results.append(eval_row)

    update_cross_role_lifts(
        results,
        docs_by_key,
        gold_by_meeting,
        embeddings=scoring_embeddings,
    )

    by_variant = aggregate_by_variant(results, variant_order=variants)
    ablation_deltas = compute_ablation_deltas(by_variant)
    by_model = aggregate_by_model(results)
    by_language = aggregate_by_language(results)

    return {
        "metadata": {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "mode": "mock" if mock else "ollama",
            "datasets": [c.meeting_id for c in cases],
            "variants": list(variants),
            "models": list(models),
            "strict_verification": strict_verification,
            "eval_embeddings_used": scoring_embeddings is not None,
            "total_runs": len(results),
        },
        "by_variant": by_variant,
        "ablation_deltas": ablation_deltas,
        "by_model": by_model,
        "by_language": by_language,
        "runs": [r.to_dict() for r in results],
    }


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.1f}%"


def _fmt_delta_pct(val: float | None) -> str:
    if val is None:
        return "—"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val * 100:.1f} pp"


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render a clean publication/thesis-ready Markdown report from evaluation output."""
    meta = payload["metadata"]
    datasets_str = ", ".join(f"`{d}`" for d in meta["datasets"])
    lines: list[str] = [
        "# Meeting Minutes Evaluation Report",
        "",
        f"- **Generated (UTC):** `{meta['generated_at_utc']}`",
        f"- **Execution Mode:** `{meta['mode']}`",
        f"- **Datasets ({len(meta['datasets'])}):** {datasets_str}",
        f"- **Variants:** {', '.join(f'`{v}`' for v in meta['variants'])}",
        f"- **Models:** {', '.join(f'`{m}`' for m in meta['models'])}",
        f"- **Total Evaluated Runs:** `{meta['total_runs']}`",
        f"- **Semantic Embeddings in Eval:** `{meta['eval_embeddings_used']}`",
        "",
        "## 1. Variant Comparison (Ablation Study)",
        "",
        "| Variant | Runs | Dec P | Dec R | Dec F1 | Act R | Owner Acc | Deadline Acc "
        "| Risk R | Risk R (Elig.) | Role NDCG@10 | Role Lift | Grounding | Halluc. "
        "| Avg Lat (s) | Avg LLM Calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["by_variant"]:
        lines.append(
            f"| `{row['variant']}` | {row['runs']} "
            f"| {_fmt_pct(row['decision_precision'])} "
            f"| {_fmt_pct(row['decision_recall'])} "
            f"| {_fmt_pct(row['decision_f1'])} "
            f"| {_fmt_pct(row['action_item_recall'])} "
            f"| {_fmt_pct(row['action_owner_accuracy'])} "
            f"| {_fmt_pct(row['action_deadline_accuracy'])} "
            f"| {_fmt_pct(row['risk_recall'])} "
            f"| {_fmt_pct(row.get('risk_recall_eligible'))} "
            f"| {row['role_ndcg_at_k']:.3f} "
            f"| {row['role_personalization_lift']:+.3f} "
            f"| {_fmt_pct(row['grounding_rate'])} "
            f"| {_fmt_pct(row['hallucination_rate'])} "
            f"| {row['latency_sec']:.2f} "
            f"| {row['llm_calls']:.1f} |"
        )
    lines.extend(
        [
            "",
            "> **Note:** `Owner Acc` and `Deadline Acc` exclude runs with zero eligible matched "
            "action items (`—` when none are eligible). `Risk R (Elig.)` excludes roles that "
            "intentionally omit `risk` from `always_include` (e.g. `preset-sales`).",
        ]
    )

    if payload["ablation_deltas"]:
        lines.extend(
            [
                "",
                "## 2. Ablation Deltas vs `baseline_single_prompt`",
                "",
                "| Variant | Δ Dec F1 | Δ Act R | Δ Risk R | Δ NDCG@10 | Δ Role Lift "
                "| Δ Grounding | Δ Halluc. | Δ Latency (s) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in payload["ablation_deltas"]:
            lines.append(
                f"| `{row['variant']}` "
                f"| {_fmt_delta_pct(row['decision_f1'])} "
                f"| {_fmt_delta_pct(row['action_item_recall'])} "
                f"| {_fmt_delta_pct(row['risk_recall'])} "
                f"| {row['role_ndcg_at_k']:+.3f} "
                f"| {row['role_personalization_lift']:+.3f} "
                f"| {_fmt_delta_pct(row['grounding_rate'])} "
                f"| {_fmt_delta_pct(row['hallucination_rate'])} "
                f"| {row['latency_sec']:+.2f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Model Comparison",
            "",
            "| Model | Runs | Dec F1 | Act R | Risk R | Role NDCG@10 | Role Lift "
            "| Grounding | Halluc. | Avg Lat (s) | Avg LLM Calls |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["by_model"]:
        lines.append(
            f"| `{row['model']}` | {row['runs']} "
            f"| {_fmt_pct(row['decision_f1'])} "
            f"| {_fmt_pct(row['action_item_recall'])} "
            f"| {_fmt_pct(row['risk_recall'])} "
            f"| {row['role_ndcg_at_k']:.3f} "
            f"| {row['role_personalization_lift']:+.3f} "
            f"| {_fmt_pct(row['grounding_rate'])} "
            f"| {_fmt_pct(row['hallucination_rate'])} "
            f"| {row['latency_sec']:.2f} "
            f"| {row['llm_calls']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Per-Language Breakdown (`pl` / `en` / `mixed`)",
            "",
            "| Language | Runs | Dec F1 | Act R | Risk R | Role NDCG@10 | Role Lift "
            "| Grounding | Halluc. | Avg Lat (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["by_language"]:
        lines.append(
            f"| `{row['language']}` | {row['runs']} "
            f"| {_fmt_pct(row['decision_f1'])} "
            f"| {_fmt_pct(row['action_item_recall'])} "
            f"| {_fmt_pct(row['risk_recall'])} "
            f"| {row['role_ndcg_at_k']:.3f} "
            f"| {row['role_personalization_lift']:+.3f} "
            f"| {_fmt_pct(row['grounding_rate'])} "
            f"| {_fmt_pct(row['hallucination_rate'])} "
            f"| {row['latency_sec']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Per-Run Detailed Results",
            "",
            "| Meeting | Lang | Role | Variant | Model | Dec F1 | Act R | Risk R "
            "| NDCG@10 | Lift | Grounding | Halluc. | Lat (s) | LLM |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for run in payload["runs"]:
        lines.append(
            f"| `{run['meeting_id']}` | `{run['language']}` | `{run['role_id']}` "
            f"| `{run['variant']}` | `{run['model_label']}` "
            f"| {_fmt_pct(run['decision_f1'])} "
            f"| {_fmt_pct(run['action_item_recall'])} "
            f"| {_fmt_pct(run['risk_recall'])} "
            f"| {run['role_ndcg_at_k']:.3f} "
            f"| {run['role_personalization_lift']:+.3f} "
            f"| {_fmt_pct(run['grounding_rate'])} "
            f"| {_fmt_pct(run['hallucination_rate'])} "
            f"| {run['latency_sec']:.2f} "
            f"| {run['llm_calls']} |"
        )

    lines.append("")
    return "\n".join(lines)


def write_eval_outputs(payload: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    """Write ``report.md``, ``results.csv``, and ``results.json`` into *output_dir*."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / "report.md"
    csv_path = output_dir / "results.csv"
    json_path = output_dir / "results.json"

    report_path.write_text(render_markdown_report(payload), encoding="utf-8")
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_FIELDNAMES))
        writer.writeheader()
        for run in payload["runs"]:
            writer.writerow(
                {k: ("" if run.get(k) is None else run.get(k)) for k in CSV_FIELDNAMES}
            )

    return {
        "report_md": report_path,
        "results_csv": csv_path,
        "results_json": json_path,
    }


def _parse_csv_list(values: Sequence[str]) -> list[str]:
    result: list[str] = []
    for v in values:
        for part in v.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in result:
                result.append(cleaned)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.run_eval",
        description="Run meeting minutes ablation & benchmark evaluation suite.",
    )
    parser.add_argument(
        "--datasets",
        default="eval/datasets",
        help="Path to datasets directory, 'all', or comma-separated case IDs.",
    )
    parser.add_argument(
        "--ami-dir",
        type=Path,
        default=None,
        help="Optional path to AMI Meeting Corpus file or directory (via eval.adapters.ami).",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(DEFAULT_VARIANTS),
        help=(
            "Ablation variants (space or comma separated): "
            + ", ".join(DEFAULT_VARIANTS)
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[DEFAULT_MODEL_PROFILE],
        help="Model profile IDs (fast_4gb, polish_7b, quality_8b) or raw Ollama model tags.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eval/reports"),
        help="Directory where report.md, results.csv, and results.json will be written.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic MockLLMClient instead of live local Ollama.",
    )
    parser.add_argument(
        "--limit-roles",
        type=int,
        default=None,
        help="Optional cap on the number of annotated roles evaluated per dataset.",
    )
    parser.add_argument(
        "--strict-verification",
        action="store_true",
        help="Enable strict verification (drop unsupported bullets).",
    )
    parser.add_argument(
        "--no-eval-embeddings",
        action="store_true",
        help="Disable embedding-assisted matching in evaluation metrics (pure lexical/keyword).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    variants = _parse_csv_list(args.variants)
    models = _parse_csv_list(args.models)
    cases = resolve_eval_cases(datasets_arg=args.datasets, ami_dir=args.ami_dir)

    payload = asyncio.run(
        run_evaluation(
            cases,
            variants=variants,
            models=models,
            mock=args.mock,
            limit_roles=args.limit_roles,
            strict_verification=args.strict_verification,
            use_eval_embeddings=not args.no_eval_embeddings,
        )
    )
    paths = write_eval_outputs(payload, args.output_dir)
    print(
        f"Evaluation complete ({payload['metadata']['total_runs']} runs). "
        f"Reports written to: {paths['report_md']}, {paths['results_csv']}, {paths['results_json']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
