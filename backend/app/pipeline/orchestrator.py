"""End-to-end PipelineOrchestrator with SQLite caching, SSE progress, and role comparison."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

from backend.app.config import Settings, get_settings
from backend.app.db.database import Database
from backend.app.db.repositories import (
    AppSettingsRepository,
    GlossaryRepository,
    MeetingRepository,
    MinutesRunRepository,
    RoleRepository,
)
from backend.app.db.seed import compute_role_hash
from backend.app.hardware import (
    HARDWARE_OVERRIDE_SETTING_KEY,
    VALID_HARDWARE_OVERRIDES,
    RuntimeTuning,
    detect_hardware,
    estimate_model_size_gb,
    resolve_effective_tier,
    resolve_runtime_tuning,
)
from backend.app.llm.client import _UNSET, LLMClient, _UnsetType, invoke_embed_batch
from backend.app.models.schemas import (
    BulletItem,
    Chunk,
    DetectedHardware,
    ExtractedFact,
    GlossaryTerm,
    GlossaryTermCreate,
    HardwareTier,
    MeetingDetail,
    MinutesDocument,
    MinutesRunDetail,
    PipelineConfig,
    ProgressEvent,
    RoleComparisonResponse,
    RoleProfile,
)

from .baseline import run_baseline_minutes
from .chunker import chunk_utterances, effective_chunk_target_tokens
from .deep_scan import run_role_deep_scan
from .extractor import extract_meeting_facts
from .reducer import fact_embedding_text, reduce_and_deduplicate_facts
from .scorer import score_facts
from .selector import select_facts_with_quotas
from .synthesizer import resolve_output_language, synthesize_minutes
from .verifier import ground_and_verify_deterministic, verify_minutes_document

ProgressCallback = Callable[[ProgressEvent], Awaitable[None]]

_UCODE_NUM_RE = re.compile(r"(\d+)")


def _ucode_sort_key(code: str) -> tuple[int, str]:
    match = _UCODE_NUM_RE.search(code)
    return (int(match.group(1)) if match else 10**9, code)


def _merge_glossaries(
    global_terms: list[GlossaryTerm],
    adhoc_terms: list[GlossaryTermCreate],
) -> list[GlossaryTerm]:
    by_key: dict[str, GlossaryTerm] = {}
    for term in global_terms:
        by_key[term.term.strip().lower()] = term
    for idx, adhoc in enumerate(adhoc_terms):
        key = adhoc.term.strip().lower()
        by_key[key] = GlossaryTerm(
            id=f"adhoc-{idx}",
            term=adhoc.term,
            expansion=adhoc.expansion,
            category=adhoc.category,
            notes=adhoc.notes,
        )
    return list(by_key.values())


def _compute_glossary_hash(glossary: list[GlossaryTerm]) -> str:
    canonical = sorted(
        (t.term.strip().lower(), t.expansion.strip(), t.notes.strip()) for t in glossary
    )
    payload = json.dumps(canonical, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _compute_base_cache_key(
    chat_model: str,
    embed_model: str,
    glossary: list[GlossaryTerm],
    enable_embeddings: bool,
) -> str:
    """Build deterministic composite cache key for base extraction invalidation."""
    glossary_hash = _compute_glossary_hash(glossary)
    emb_key = embed_model if enable_embeddings else "none"
    return f"{chat_model}|emb={emb_key}|gloss={glossary_hash}|use_emb={int(enable_embeddings)}"


def _collect_doc_bullets(doc: MinutesDocument) -> list[BulletItem]:
    """Flatten all 5 bullet sections while avoiding duplicate copies of the same bullet."""
    raw: list[BulletItem] = [
        *doc.for_you,
        *doc.decisions,
        *doc.action_items,
        *doc.risks_and_questions,
        *doc.other_topics,
    ]
    seen: set[tuple[tuple[str, ...], str]] = set()
    unique: list[BulletItem] = []
    for bullet in raw:
        key = (tuple(sorted(bullet.utterance_codes)), bullet.text.strip().lower())
        if key not in seen:
            seen.add(key)
            unique.append(bullet)
    return unique


class PipelineOrchestrator:
    """Coordinates all 8 pipeline stages, SQLite extraction caching, Deep Scan, and comparison."""

    def __init__(
        self,
        db: Database | Any | None = None,
        llm: LLMClient | None = None,
        settings: Settings | None = None,
        *,
        repo: Database | Any | None = None,
        detected_hardware: DetectedHardware | None = None,
        app_settings: AppSettingsRepository | None = None,
    ) -> None:
        target = db if db is not None else repo
        if target is None:
            raise ValueError("Either `db` or `repo` must be provided to PipelineOrchestrator.")
        if llm is None:
            raise ValueError("`llm` must be provided to PipelineOrchestrator.")

        self.settings = settings or get_settings()
        self.llm = llm
        self.detected_hardware: DetectedHardware | None = detected_hardware
        self._extraction_locks: dict[str, asyncio.Lock] = {}

        if isinstance(target, Database):
            self.db: Database | None = target
            self.meetings = MeetingRepository(target)
            self.roles = RoleRepository(target)
            self.glossary = GlossaryRepository(target)
            self.runs = MinutesRunRepository(target)
            self.app_settings: AppSettingsRepository | None = (
                app_settings if app_settings is not None else AppSettingsRepository(target)
            )
        elif hasattr(target, "meetings") and hasattr(target, "roles"):
            self.db = getattr(target, "db", None)
            self.meetings = target.meetings
            self.roles = target.roles
            self.glossary = target.glossary
            self.runs = target.runs
            self.app_settings = (
                app_settings if app_settings is not None else getattr(target, "app_settings", None)
            )
        else:
            raise TypeError(
                "Expected a Database instance or repository bundle exposing "
                "`meetings`, `roles`, `glossary`, and `runs`."
            )

    async def _resolve_hardware_tuning(
        self,
        chat_model: str,
        profile_num_ctx: int,
    ) -> tuple[HardwareTier, RuntimeTuning, int]:
        """Resolve effective hardware tier, model-size-aware tuning, and safe ``num_ctx``."""
        if self.detected_hardware is None:
            self.detected_hardware = detect_hardware()
        hw = self.detected_hardware

        persisted_override: str | None = None
        if self.app_settings is not None:
            try:
                persisted_override = self.app_settings.get(HARDWARE_OVERRIDE_SETTING_KEY)
            except Exception:
                persisted_override = None

        override = (
            persisted_override
            if persisted_override in VALID_HARDWARE_OVERRIDES
            else self.settings.hardware_override
        )
        effective_tier = resolve_effective_tier(hw, override)

        live_sizes: dict[str, float] | None = None
        list_sizes = getattr(self.llm, "list_model_sizes", None)
        if callable(list_sizes):
            try:
                live_sizes = await list_sizes()
            except Exception:
                live_sizes = None

        model_size_gb = estimate_model_size_gb(chat_model, live_sizes)
        tuning = resolve_runtime_tuning(effective_tier, hw, model_size_gb=model_size_gb)
        if tuning.chat_num_ctx > 0 and profile_num_ctx > 0:
            effective_num_ctx = min(tuning.chat_num_ctx, profile_num_ctx)
        else:
            effective_num_ctx = tuning.chat_num_ctx if tuning.chat_num_ctx > 0 else profile_num_ctx
        return effective_tier, tuning, effective_num_ctx

    def _get_meeting_lock(self, meeting_id: str) -> asyncio.Lock:
        lock = self._extraction_locks.get(meeting_id)
        if lock is None:
            lock = asyncio.Lock()
            self._extraction_locks[meeting_id] = lock
        return lock

    @staticmethod
    async def _emit(
        on_progress: ProgressCallback | None,
        *,
        stage: str,
        message: str,
        current: int = 0,
        total: int = 0,
        percent: float = 0.0,
        status: str = "running",
        run_id: str | None = None,
        error: str | None = None,
    ) -> None:
        if on_progress is None:
            return
        await on_progress(
            ProgressEvent(
                stage=stage,
                message=message,
                current=current,
                total=total,
                percent=percent,
                status=status,  # type: ignore[arg-type]
                run_id=run_id,
                error=error,
            )
        )

    def _snapshot_llm_counters(self) -> tuple[int, int]:
        chat_calls = int(getattr(self.llm, "chat_json_calls", 0)) + int(
            getattr(self.llm, "chat_text_calls", 0)
        )
        embed_calls = int(getattr(self.llm, "embed_calls", 0))
        return chat_calls, embed_calls

    async def _ensure_base_extraction_cache(
        self,
        meeting: MeetingDetail,
        glossary: list[GlossaryTerm],
        config: PipelineConfig,
        *,
        chat_model: str,
        embed_model: str,
        num_ctx: int,
        num_gpu: int | None = None,
        num_thread: int | None = None,
        embed_num_gpu: int | None | _UnsetType = _UNSET,
        chunk_target_tokens: int | None = None,
        think: bool | None = None,
        on_progress: ProgressCallback | None,
        stage_latencies_ms: dict[str, float],
    ) -> tuple[
        list[Chunk],
        dict[int, list[float]],
        list[ExtractedFact],
        dict[str, list[float]],
        bool,
        int,
    ]:
        """Load cached role-agnostic chunks & base facts from SQLite, or run Map-Reduce."""
        meeting_id = meeting.id
        expected_cache_key = _compute_base_cache_key(
            chat_model=chat_model,
            embed_model=embed_model,
            glossary=glossary,
            enable_embeddings=config.enable_embeddings,
        )

        async with self._get_meeting_lock(meeting_id):
            latest_meeting = self.meetings.get_meeting(meeting_id)
            stored_cache_key = (
                latest_meeting.extraction_model
                if latest_meeting is not None
                else meeting.extraction_model
            )
            cache_valid = (
                not config.force_reextract
                and self.meetings.has_base_cache(meeting_id)
                and stored_cache_key == expected_cache_key
            )

            if cache_valid:
                t0 = time.perf_counter()
                await self._emit(
                    on_progress,
                    stage="cache",
                    message="Wykorzystanie cache ekstrakcji z SQLite (pominięto Map-Reduce).",
                    percent=45.0,
                )
                cached_chunks = self.meetings.get_chunks(meeting_id)
                cached_facts = self.meetings.get_extracted_facts(meeting_id, scope="base")

                chunks: list[Chunk] = [c for c, _ in cached_chunks]
                chunk_embeddings: dict[int, list[float]] = {
                    c.chunk_index: emb.tolist()
                    for c, emb in cached_chunks
                    if emb is not None and emb.size > 0
                }
                base_facts: list[ExtractedFact] = [f for f, _ in cached_facts]
                fact_embeddings: dict[str, list[float]] = {
                    f.id: emb.tolist()
                    for f, emb in cached_facts
                    if emb is not None and emb.size > 0
                }

                # Backfill missing embeddings in a single batched call if needed.
                # Chunk embeddings are ONLY needed when Role Deep Scan is enabled.
                if config.enable_embeddings:
                    missing_chunks = (
                        [c for c in chunks if c.chunk_index not in chunk_embeddings]
                        if config.enable_deep_scan
                        else []
                    )
                    missing_facts = [f for f in base_facts if f.id not in fact_embeddings]
                    if missing_chunks or missing_facts:
                        batch_texts = [c.text for c in missing_chunks] + [
                            fact_embedding_text(f) for f in missing_facts
                        ]
                        batch_vecs = await invoke_embed_batch(
                            self.llm,
                            batch_texts,
                            model=embed_model,
                            num_gpu=embed_num_gpu,
                        )
                        c_count = len(missing_chunks)
                        for chunk_obj, vec in zip(
                            missing_chunks, batch_vecs[:c_count], strict=True
                        ):
                            chunk_embeddings[chunk_obj.chunk_index] = list(vec)
                        for fact_obj, vec in zip(missing_facts, batch_vecs[c_count:], strict=True):
                            fact_embeddings[fact_obj.id] = list(vec)
                        if missing_chunks:
                            self.meetings.save_chunks(
                                meeting_id,
                                chunks,
                                embeddings=[chunk_embeddings.get(c.chunk_index) for c in chunks],
                            )
                        if missing_facts:
                            self.meetings.save_extracted_facts(
                                meeting_id,
                                base_facts,
                                scope="base",
                                embeddings=[fact_embeddings.get(f.id) for f in base_facts],
                                extraction_model=expected_cache_key,
                            )

                stage_latencies_ms["cache"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return chunks, chunk_embeddings, base_facts, fact_embeddings, True, len(base_facts)

            # Cache miss (or force_reextract / cache key changed) -> run Map-Reduce.
            if config.force_reextract or self.meetings.has_base_cache(meeting_id):
                self.meetings.clear_extraction_cache(meeting_id)

            # Stage 2: Chunking
            t_chunk = time.perf_counter()
            await self._emit(
                on_progress,
                stage="chunking",
                message=f"Dzielenie {len(meeting.utterances)} wypowiedzi na chunki...",
                percent=10.0,
            )
            requested_chunk_target = (
                min(self.settings.chunk_target_tokens, chunk_target_tokens)
                if chunk_target_tokens is not None and chunk_target_tokens > 0
                else self.settings.chunk_target_tokens
            )
            target_tokens = effective_chunk_target_tokens(
                requested_chunk_target,
                num_ctx,
            )
            chunks = chunk_utterances(
                meeting.utterances,
                target_tokens=target_tokens,
                overlap_utterances=self.settings.chunk_overlap_utterances,
            )
            stage_latencies_ms["chunking"] = round((time.perf_counter() - t_chunk) * 1000.0, 2)

            # Stage 3: Map extraction (LLM Phase #1)
            t_ext = time.perf_counter()
            total_chunks = len(chunks)
            await self._emit(
                on_progress,
                stage="extracting",
                message=f"Ekstrakcja faktów z {total_chunks} chunków...",
                current=0,
                total=total_chunks,
                percent=15.0,
            )

            async def _chunk_progress(current: int, total: int) -> None:
                pct = 15.0 + 30.0 * (current / max(1, total))
                await self._emit(
                    on_progress,
                    stage="extracting",
                    message=f"Ekstrakcja faktów: chunk {current}/{total}",
                    current=current,
                    total=total,
                    percent=round(pct, 1),
                )

            raw_facts = await extract_meeting_facts(
                chunks,
                glossary,
                self.llm,
                model=chat_model,
                num_ctx=num_ctx,
                num_gpu=num_gpu,
                num_thread=num_thread,
                think=think,
                on_progress=_chunk_progress,
            )
            stage_latencies_ms["extracting"] = round((time.perf_counter() - t_ext) * 1000.0, 2)

            # Stage 4: Embedding + Reduce/Deduplication (batched bge-m3 phase)
            t_red = time.perf_counter()
            await self._emit(
                on_progress,
                stage="reducing",
                message=f"Scalanie i deduplikacja {len(raw_facts)} surowych faktów...",
                percent=50.0,
            )
            chunk_embeddings = {}
            if config.enable_embeddings and config.enable_deep_scan and chunks:
                chunk_vecs = await invoke_embed_batch(
                    self.llm,
                    [c.text for c in chunks],
                    model=embed_model,
                    num_gpu=embed_num_gpu,
                )
                chunk_embeddings = {
                    chunk_obj.chunk_index: list(vec)
                    for chunk_obj, vec in zip(chunks, chunk_vecs, strict=True)
                }

            base_facts, fact_embeddings = await reduce_and_deduplicate_facts(
                raw_facts,
                self.llm,
                embed_model=embed_model,
                chat_model=chat_model,
                enable_embeddings=config.enable_embeddings,
                sim_threshold=self.settings.dedup_sim_threshold,
                auto_merge_threshold=self.settings.dedup_auto_merge_threshold,
                use_llm_merge=self.settings.use_llm_reduce_merge,
                num_ctx=num_ctx,
                num_gpu=num_gpu,
                num_thread=num_thread,
                embed_num_gpu=embed_num_gpu,
                think=think,
            )

            self.meetings.save_chunks(
                meeting_id,
                chunks,
                embeddings=[chunk_embeddings.get(c.chunk_index) for c in chunks]
                if chunk_embeddings
                else None,
            )
            self.meetings.save_extracted_facts(
                meeting_id,
                base_facts,
                scope="base",
                embeddings=[fact_embeddings.get(f.id) for f in base_facts]
                if fact_embeddings
                else None,
                extraction_model=expected_cache_key,
            )
            stage_latencies_ms["reducing"] = round((time.perf_counter() - t_red) * 1000.0, 2)
            return chunks, chunk_embeddings, base_facts, fact_embeddings, False, len(raw_facts)

    async def _run_or_load_deep_scan(
        self,
        *,
        meeting_id: str,
        chunks: list[Chunk],
        chunk_embeddings: dict[int, list[float]],
        base_facts: list[ExtractedFact],
        base_fact_embeddings: dict[str, list[float]] | None = None,
        role: RoleProfile,
        glossary: list[GlossaryTerm],
        config: PipelineConfig,
        chat_model: str,
        embed_model: str,
        num_ctx: int,
        num_gpu: int | None = None,
        num_thread: int | None = None,
        embed_num_gpu: int | None | _UnsetType = _UNSET,
        think: bool | None = None,
        on_progress: ProgressCallback | None,
        stage_latencies_ms: dict[str, float],
    ) -> tuple[list[ExtractedFact], dict[str, list[float]], bool]:
        t_ds = time.perf_counter()
        role_hash = compute_role_hash(role)

        if not config.force_reextract and self.meetings.has_role_deep_scan(meeting_id, role_hash):
            await self._emit(
                on_progress,
                stage="deep_scan",
                message=f"Wykorzystanie cache Role Deep Scan dla roli {role.name}.",
                percent=60.0,
            )
            cached = self.meetings.get_extracted_facts(
                meeting_id,
                scope="role_deep_scan",
                role_hash=role_hash,
            )
            ds_facts = [f for f, _ in cached]
            ds_embs: dict[str, list[float]] = {
                f.id: emb.tolist() for f, emb in cached if emb is not None and emb.size > 0
            }
            if config.enable_embeddings and ds_facts:
                missing = [f for f in ds_facts if f.id not in ds_embs]
                if missing:
                    vecs = await invoke_embed_batch(
                        self.llm,
                        [fact_embedding_text(f) for f in missing],
                        model=embed_model,
                        num_gpu=embed_num_gpu,
                    )
                    for fact_obj, vec in zip(missing, vecs, strict=True):
                        ds_embs[fact_obj.id] = list(vec)
                    self.meetings.save_extracted_facts(
                        meeting_id,
                        ds_facts,
                        scope="role_deep_scan",
                        role_hash=role_hash,
                        embeddings=[ds_embs.get(f.id) for f in ds_facts],
                    )
            stage_latencies_ms["deep_scan"] = round((time.perf_counter() - t_ds) * 1000.0, 2)
            return ds_facts, ds_embs, True

        await self._emit(
            on_progress,
            stage="deep_scan",
            message=f"Role Deep Scan dla roli {role.name}...",
            percent=58.0,
        )
        ds_facts = await run_role_deep_scan(
            chunks=chunks,
            chunk_embeddings=chunk_embeddings,
            base_facts=base_facts,
            role=role,
            glossary=glossary,
            llm=self.llm,
            embed_model=embed_model,
            chat_model=chat_model,
            num_ctx=num_ctx,
            num_gpu=num_gpu,
            num_thread=num_thread,
            embed_num_gpu=embed_num_gpu,
            top_k=self.settings.deep_scan_top_k,
            enable_embeddings=config.enable_embeddings,
            think=think,
            base_fact_embeddings=base_fact_embeddings,
        )

        ds_embs = {}
        if config.enable_embeddings and ds_facts:
            vecs = await invoke_embed_batch(
                self.llm,
                [fact_embedding_text(f) for f in ds_facts],
                model=embed_model,
                num_gpu=embed_num_gpu,
            )
            ds_embs = {
                fact_obj.id: list(vec) for fact_obj, vec in zip(ds_facts, vecs, strict=True)
            }

        self.meetings.save_extracted_facts(
            meeting_id,
            ds_facts,
            scope="role_deep_scan",
            role_hash=role_hash,
            embeddings=[ds_embs.get(f.id) for f in ds_facts] if ds_embs else None,
        )
        self.meetings.record_role_deep_scan(
            meeting_id=meeting_id,
            role_profile_id=role.id,
            role_hash=role_hash,
            model_name=chat_model,
            extra_facts_count=len(ds_facts),
        )
        stage_latencies_ms["deep_scan"] = round((time.perf_counter() - t_ds) * 1000.0, 2)
        return ds_facts, ds_embs, False

    async def run_meeting_minutes(
        self,
        meeting_id: str,
        role_profile_id: str,
        config: PipelineConfig,
        on_progress: ProgressCallback | None = None,
    ) -> MinutesRunDetail:
        """Execute baseline or full 8-stage personalized pipeline and persist the run."""
        t_total = time.perf_counter()
        stage_latencies_ms: dict[str, float] = {}
        chat_start, embed_start = self._snapshot_llm_counters()

        t_parse = time.perf_counter()
        meeting = self.meetings.get_meeting(meeting_id)
        if meeting is None:
            raise ValueError(f"Meeting not found: {meeting_id!r}")
        role = self.roles.get_role(role_profile_id)
        if role is None:
            raise ValueError(f"Role profile not found: {role_profile_id!r}")

        combined_glossary = _merge_glossaries(
            self.glossary.list_terms(),
            meeting.adhoc_glossary,
        )
        chat_model, profile_num_ctx, disable_thinking = self.settings.resolve_model(
            config.model_profile,
            config.model_name,
        )
        hardware_tier, tuning, num_ctx = await self._resolve_hardware_tuning(
            chat_model,
            profile_num_ctx,
        )
        num_gpu = tuning.chat_num_gpu
        num_thread = tuning.chat_num_thread
        embed_num_gpu = tuning.embed_num_gpu
        chunk_target_tokens = tuning.chunk_target_tokens
        think_flag: bool | None = False if disable_thinking else None
        embed_model = self.settings.embedding_model

        await self._emit(
            on_progress,
            stage="parsing",
            message=(
                f"Załadowano spotkanie „{meeting.title}” "
                f"({len(meeting.utterances)} wypowiedzi) dla roli {role.name}."
            ),
            percent=5.0,
        )
        stage_latencies_ms["parsing"] = round((time.perf_counter() - t_parse) * 1000.0, 2)

        # ---- Mode A: Single-prompt baseline ----
        if config.mode == "baseline":
            t_syn = time.perf_counter()
            await self._emit(
                on_progress,
                stage="synthesizing",
                message=f"Generowanie baseline (1 prompt, model {chat_model})...",
                percent=40.0,
            )
            baseline_doc = await run_baseline_minutes(
                meeting.utterances,
                meeting.title,
                role,
                combined_glossary,
                config,
                self.llm,
                settings=self.settings,
                num_ctx=num_ctx,
                num_gpu=num_gpu,
                num_thread=num_thread,
                think=think_flag,
                detected_language=meeting.detected_language,
            )
            resolved_lang = resolve_output_language(
                config.output_language,
                meeting.detected_language,
            )
            baseline_doc = baseline_doc.model_copy(
                update={
                    "meeting_title": meeting.title,
                    "role_name": role.name,
                    "output_language": resolved_lang,
                }
            )
            stage_latencies_ms["synthesizing"] = round((time.perf_counter() - t_syn) * 1000.0, 2)

            t_ver = time.perf_counter()
            await self._emit(
                on_progress,
                stage="verifying",
                message="Weryfikacja deterministyczna cytowań (Stage 1)...",
                percent=85.0,
            )
            verified_doc, verify_metrics = ground_and_verify_deterministic(
                baseline_doc,
                meeting.utterances,
                strict_verification=config.strict_verification,
            )
            stage_latencies_ms["verifying"] = round((time.perf_counter() - t_ver) * 1000.0, 2)

            chat_end, embed_end = self._snapshot_llm_counters()
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
            metrics: dict[str, Any] = {
                "mode": "baseline",
                "model_name": chat_model,
                "embedding_model": embed_model,
                "hardware_tier": hardware_tier,
                "chat_num_gpu": num_gpu,
                "embed_num_gpu": embed_num_gpu,
                "chat_num_ctx": num_ctx,
                "chat_num_thread": num_thread,
                "cache_hit": False,
                "deep_scan_enabled": False,
                "deep_scan_cache_hit": False,
                "deep_scan_facts_count": 0,
                "stage_latencies_ms": stage_latencies_ms,
                "total_latency_ms": total_ms,
                "total_seconds": round(total_ms / 1000.0, 2),
                "chunks_count": 0,
                "llm_calls": max(0, chat_end - chat_start),
                "embed_calls": max(0, embed_end - embed_start),
                "verification": verify_metrics,
                "dropped_unsupported_count": verify_metrics["dropped_unsupported_count"],
                "grounding_rate": verify_metrics["grounding_rate"],
            }
            run = self.runs.create_run(
                meeting_id=meeting_id,
                role_profile_id=role.id,
                role_name=role.name,
                config=config,
                generated_minutes=verified_doc,
                metrics=metrics,
            )
            await self._emit(
                on_progress,
                stage="completed",
                message="Zakończono generowanie minutes (tryb baseline).",
                current=1,
                total=1,
                percent=100.0,
                status="completed",
                run_id=run.id,
            )
            return run

        # ---- Mode B: Full 8-stage pipeline ----
        (
            chunks,
            chunk_embeddings,
            base_facts,
            fact_embeddings,
            cache_hit,
            raw_facts_count,
        ) = await self._ensure_base_extraction_cache(
            meeting,
            combined_glossary,
            config,
            chat_model=chat_model,
            embed_model=embed_model,
            num_ctx=num_ctx,
            num_gpu=num_gpu,
            num_thread=num_thread,
            embed_num_gpu=embed_num_gpu,
            chunk_target_tokens=chunk_target_tokens,
            think=think_flag,
            on_progress=on_progress,
            stage_latencies_ms=stage_latencies_ms,
        )

        deep_scan_facts: list[ExtractedFact] = []
        deep_scan_cache_hit = False
        if config.enable_deep_scan:
            deep_scan_facts, ds_embs, deep_scan_cache_hit = await self._run_or_load_deep_scan(
                meeting_id=meeting_id,
                chunks=chunks,
                chunk_embeddings=chunk_embeddings,
                base_facts=base_facts,
                base_fact_embeddings=fact_embeddings,
                role=role,
                glossary=combined_glossary,
                config=config,
                chat_model=chat_model,
                embed_model=embed_model,
                num_ctx=num_ctx,
                num_gpu=num_gpu,
                num_thread=num_thread,
                embed_num_gpu=embed_num_gpu,
                think=think_flag,
                on_progress=on_progress,
                stage_latencies_ms=stage_latencies_ms,
            )
            fact_embeddings.update(ds_embs)

        seen_fact_ids: set[str] = set()
        all_facts: list[ExtractedFact] = []
        for fact in [*base_facts, *deep_scan_facts]:
            if fact.id not in seen_fact_ids:
                seen_fact_ids.add(fact.id)
                all_facts.append(fact)

        # Stage 5 & 6: Hybrid Scoring + Quota Selection
        t_score = time.perf_counter()
        await self._emit(
            on_progress,
            stage="scoring",
            message=f"Hybrydowy scoring i selekcja {len(all_facts)} faktów dla roli {role.name}...",
            percent=68.0,
        )
        scored_facts = await score_facts(
            all_facts,
            role,
            self.settings,
            self.llm,
            fact_embeddings=fact_embeddings,
            enable_embeddings=config.enable_embeddings,
            enable_llm_scoring=config.enable_llm_scoring,
            chat_model=chat_model,
            embed_model=embed_model,
            num_ctx=num_ctx,
            think=think_flag,
            num_gpu=num_gpu,
            num_thread=num_thread,
            embed_num_gpu=embed_num_gpu,
        )
        selected_facts = select_facts_with_quotas(
            scored_facts,
            role,
            global_threshold=self.settings.global_threshold,
            role_threshold=self.settings.role_threshold,
        )
        stage_latencies_ms["scoring"] = round((time.perf_counter() - t_score) * 1000.0, 2)

        # Stage 7: Synthesis
        t_syn = time.perf_counter()
        await self._emit(
            on_progress,
            stage="synthesizing",
            message=f"Synteza finalnych minutes z {len(selected_facts)} wybranych faktów...",
            percent=80.0,
        )
        draft_doc = await synthesize_minutes(
            selected_facts,
            meeting.title,
            role,
            config.output_language,
            meeting.detected_language,
            combined_glossary,
            self.llm,
            model=chat_model,
            num_ctx=num_ctx,
            think=think_flag,
            num_gpu=num_gpu,
            num_thread=num_thread,
            fast_synthesis=config.fast_synthesis,
        )
        stage_latencies_ms["synthesizing"] = round((time.perf_counter() - t_syn) * 1000.0, 2)

        # Stage 8: Two-stage Verification
        t_ver = time.perf_counter()
        await self._emit(
            on_progress,
            stage="verifying",
            message="Dwustopniowa weryfikacja cytowań i wierności...",
            percent=92.0,
        )
        verified_doc, verify_metrics = await verify_minutes_document(
            draft_doc,
            meeting.utterances,
            config,
            self.llm,
            model=chat_model,
            num_ctx=num_ctx,
            think=think_flag,
            num_gpu=num_gpu,
            num_thread=num_thread,
            source_fact_texts={sf.fact.content.strip().lower() for sf in selected_facts},
        )
        stage_latencies_ms["verifying"] = round((time.perf_counter() - t_ver) * 1000.0, 2)

        chat_end, embed_end = self._snapshot_llm_counters()
        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)

        metrics = {
            "mode": "pipeline",
            "model_name": chat_model,
            "embedding_model": embed_model,
            "hardware_tier": hardware_tier,
            "chat_num_gpu": num_gpu,
            "embed_num_gpu": embed_num_gpu,
            "chat_num_ctx": num_ctx,
            "chat_num_thread": num_thread,
            "chunk_target_tokens": chunk_target_tokens,
            "cache_hit": cache_hit,
            "deep_scan_enabled": config.enable_deep_scan,
            "deep_scan_cache_hit": deep_scan_cache_hit,
            "deep_scan_facts_count": len(deep_scan_facts),
            "chunk_count": len(chunks),
            "chunks_count": len(chunks),
            "facts_extracted": raw_facts_count,
            "facts_after_dedup": len(base_facts),
            "base_facts_count": len(base_facts),
            "total_facts_count": len(all_facts),
            "selected_facts_count": len(selected_facts),
            "stage_latencies_ms": stage_latencies_ms,
            "total_latency_ms": total_ms,
            "total_seconds": round(total_ms / 1000.0, 2),
            "llm_calls": max(0, chat_end - chat_start),
            "embed_calls": max(0, embed_end - embed_start),
            "verification": verify_metrics,
            "dropped_unsupported_count": verify_metrics["dropped_unsupported_count"],
            "grounding_rate": verify_metrics["grounding_rate"],
        }

        run = self.runs.create_run(
            meeting_id=meeting_id,
            role_profile_id=role.id,
            role_name=role.name,
            config=config,
            generated_minutes=verified_doc,
            metrics=metrics,
        )
        await self._emit(
            on_progress,
            stage="completed",
            message="Zakończono generowanie spersonalizowanych minutes.",
            current=1,
            total=1,
            percent=100.0,
            status="completed",
            run_id=run.id,
        )
        return run

    @staticmethod
    def compare_runs(
        run_a: MinutesRunDetail,
        run_b: MinutesRunDetail,
    ) -> RoleComparisonResponse:
        """Compare two role runs on the same meeting into shared citations vs role-unique items."""
        doc_a = run_a.edited_minutes or run_a.generated_minutes
        doc_b = run_b.edited_minutes or run_b.generated_minutes

        bullets_a = _collect_doc_bullets(doc_a)
        bullets_b = _collect_doc_bullets(doc_b)

        codes_a = {code for b in bullets_a for code in b.utterance_codes}
        codes_b = {code for b in bullets_b for code in b.utterance_codes}
        shared_codes = sorted(codes_a & codes_b, key=_ucode_sort_key)

        texts_a = {b.text.strip().lower() for b in bullets_a}
        texts_b = {b.text.strip().lower() for b in bullets_b}

        only_a = [
            b
            for b in bullets_a
            if (b.utterance_codes and not (set(b.utterance_codes) & codes_b))
            or (not b.utterance_codes and b.text.strip().lower() not in texts_b)
        ]
        only_b = [
            b
            for b in bullets_b
            if (b.utterance_codes and not (set(b.utterance_codes) & codes_a))
            or (not b.utterance_codes and b.text.strip().lower() not in texts_a)
        ]

        return RoleComparisonResponse(
            run_a=run_a,
            run_b=run_b,
            shared_utterance_codes=shared_codes,
            only_a_bullets=only_a,
            only_b_bullets=only_b,
        )
