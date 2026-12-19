"""Stage 5: Hybrid scoring of extracted facts (global_importance + role_relevance)."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, Field

from backend.app.config import Settings
from backend.app.llm.client import (
    _UNSET,
    LLMClient,
    _UnsetType,
    invoke_chat_json,
    invoke_embed_batch,
)
from backend.app.models.schemas import ExtractedFact, RoleProfile

_TOKEN_RE = re.compile(r"[a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]+")
_ROLE_SCORE_BATCH_SIZE = 40
_EMB_FOCUS_FLOOR = 0.33
_EMB_FOCUS_CEIL = 0.54
_EMB_DEPRIO_FLOOR = 0.44
_EMB_DEPRIO_SPAN = 0.25
_EMB_LEXICAL_BONUS = 0.12
_EMB_REL_MIN_FOCUS = 0.38
_EMB_REL_MIN_SPREAD = 0.03
_EMB_ABS_WEIGHT = 0.55
_EMB_REL_WEIGHT = 0.45


class ScoredFact(BaseModel):
    """Extracted fact enriched with hybrid global_importance and role_relevance breakdowns."""

    fact: ExtractedFact
    global_importance: float = Field(ge=0.0, le=1.0)
    role_relevance: float = Field(ge=0.0, le=1.0)
    heuristic_global: float = Field(ge=0.0, le=1.0)
    llm_global: float = Field(ge=0.0, le=1.0)
    embedding_role: float = Field(ge=0.0, le=1.0)
    llm_role: float | None = Field(default=None, ge=0.0, le=1.0)
    max_focus_sim: float = 0.0
    max_deprioritize_sim: float = 0.0


class _FactRoleScoreItem(BaseModel):
    idx: int
    role_relevance: float


class _BatchRoleScoreResult(BaseModel):
    scores: list[_FactRoleScoreItem] = Field(default_factory=list)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _deprio_excess_penalty(max_deprio: float, deprioritize_lambda: float) -> float:
    if max_deprio <= _EMB_DEPRIO_FLOOR:
        return 0.0
    return deprioritize_lambda * max(0.0, (max_deprio - _EMB_DEPRIO_FLOOR) / _EMB_DEPRIO_SPAN)


def _calibrate_embedding_role_score(
    max_focus: float,
    max_deprio: float,
    lexical_focus: float,
    deprioritize_lambda: float,
    *,
    relative_norm: float | None = None,
) -> float:
    """Calibrate anisotropic embedding cosines (e.g. bge-m3) into [0.0, 1.0].

    Live ``bge-m3`` measurements on Polish meeting facts show real focus cosines in
    ``[0.34, 0.59]`` depending on role wording. Affine calibration stretches
    ``[0.33, 0.54] -> [0.0, 1.0]``, penalizes excess deprioritize similarity above
    ``0.44``, optionally blends within-meeting relative normalization for facts with
    ``max_focus >= 0.38``, and adds a light stem-match bonus.
    """
    focus_cal = _clamp01((max_focus - _EMB_FOCUS_FLOOR) / (_EMB_FOCUS_CEIL - _EMB_FOCUS_FLOOR))
    deprio_penalty = _deprio_excess_penalty(max_deprio, deprioritize_lambda)
    abs_base = _clamp01(focus_cal - deprio_penalty)
    if relative_norm is not None and max_focus >= _EMB_REL_MIN_FOCUS:
        blended = _EMB_ABS_WEIGHT * abs_base + _EMB_REL_WEIGHT * _clamp01(relative_norm)
    else:
        blended = abs_base
    return _clamp01(blended + _EMB_LEXICAL_BONUS * _clamp01(lexical_focus))


def fact_to_embedding_text(fact: ExtractedFact) -> str:
    """Build a compact canonical string representation of a fact for embedding or matching."""
    parts = [fact.content.strip()]
    if fact.topic_tags:
        parts.append(" ".join(tag.strip() for tag in fact.topic_tags if tag.strip()))
    if fact.owner:
        parts.append(fact.owner.strip())
    if fact.deadline:
        parts.append(fact.deadline.strip())
    return " | ".join(part for part in parts if part)


def compute_heuristic_global_importance(fact: ExtractedFact) -> float:
    """Compute deterministic heuristic global importance in [0.0, 1.0]."""
    fact_type = fact.fact_type
    has_owner = bool(fact.owner and fact.owner.strip())
    has_deadline = bool(fact.deadline and fact.deadline.strip())

    if fact_type == "decision":
        base = 0.85
    elif fact_type == "action_item":
        if has_owner and has_deadline:
            base = 0.88
        elif has_owner:
            base = 0.78
        else:
            base = 0.70
    elif fact_type == "risk":
        base = 0.78
    elif fact_type == "metric":
        base = 0.65
    elif fact_type == "open_question":
        base = 0.60
    else:
        base = 0.45

    unique_utterances = len({code.strip() for code in fact.utterance_codes if code.strip()})
    consensus_bonus = min(0.10, 0.03 * max(0, unique_utterances - 1))
    return _clamp01(base + consensus_bonus)


def cosine_similarity(
    vec_a: Sequence[float] | np.ndarray,
    vec_b: Sequence[float] | np.ndarray,
) -> float:
    """Compute cosine similarity between two 1D vectors (returns 0.0 for zero vectors)."""
    a = np.asarray(vec_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float64).reshape(-1)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _tokenize(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 2}


def _lexical_similarity(fact_text: str, topic: str) -> float:
    """Stem-aware lexical overlap fallback when embeddings are disabled."""
    topic_clean = topic.strip().lower()
    fact_clean = fact_text.strip().lower()
    if not topic_clean or not fact_clean:
        return 0.0
    if topic_clean in fact_clean:
        return 0.90

    topic_tokens = _tokenize(topic_clean)
    fact_tokens = _tokenize(fact_clean)
    if not topic_tokens or not fact_tokens:
        return 0.0

    matched = 0.0
    for t_tok in topic_tokens:
        if t_tok in fact_tokens:
            matched += 1.0
        elif len(t_tok) >= 4:
            prefix = t_tok[:4]
            if any(f_tok.startswith(prefix) for f_tok in fact_tokens if len(f_tok) >= 4):
                matched += 0.75

    coverage = matched / len(topic_tokens)
    jaccard = matched / max(1.0, len(topic_tokens | fact_tokens))
    return _clamp01(0.75 * coverage + 0.25 * jaccard)


async def _score_role_relevance_llm(
    facts: list[ExtractedFact],
    role: RoleProfile,
    llm: LLMClient,
    *,
    chat_model: str | None,
    num_ctx: int,
    think: bool | None,
    num_gpu: int | None = None,
    num_thread: int | None = None,
) -> dict[str, float]:
    """Batched LLM role-relevance scoring returning ``fact_id -> score`` in [0, 1]."""
    scores: dict[str, float] = {}
    if not facts:
        return scores

    focus_str = ", ".join(role.focus_topics) or "(none)"
    deprio_str = ", ".join(role.deprioritize) or "(none)"
    system_prompt = (
        "You score meeting facts for relevance to a specific reader role. "
        "Return JSON with a `scores` list containing `{idx, role_relevance}` "
        "for every 1-based fact number `idx`, with `role_relevance` in [0.0, 1.0]. "
        "Give high scores (0.75-1.0) to facts matching focus topics and low scores "
        "(0.0-0.3) to deprioritized topics."
    )
    role_header = (
        f"Role: {role.name}\n"
        f"Focus topics: {focus_str}\n"
        f"Deprioritize: {deprio_str}\n\n"
        "Facts:\n"
    )

    for start in range(0, len(facts), _ROLE_SCORE_BATCH_SIZE):
        batch = facts[start : start + _ROLE_SCORE_BATCH_SIZE]
        lines = [
            f"{idx}. [{f.fact_type}] {f.content}"
            for idx, f in enumerate(batch, start=1)
        ]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": role_header + "\n".join(lines)},
        ]
        result = await invoke_chat_json(
            llm,
            messages,
            _BatchRoleScoreResult,
            temperature=0.05,
            num_ctx=num_ctx,
            model=chat_model,
            think=think,
            num_gpu=num_gpu,
            num_thread=num_thread,
        )
        for item in result.scores:
            if 1 <= item.idx <= len(batch):
                scores[batch[item.idx - 1].id] = _clamp01(item.role_relevance)
    return scores


async def score_facts(
    facts: list[ExtractedFact],
    role: RoleProfile,
    settings: Settings,
    llm: LLMClient,
    *,
    fact_embeddings: dict[str, list[float] | np.ndarray] | None = None,
    enable_embeddings: bool = True,
    enable_llm_scoring: bool = True,
    chat_model: str | None = None,
    embed_model: str | None = None,
    num_ctx: int = 4096,
    think: bool | None = None,
    num_gpu: int | None = None,
    num_thread: int | None = None,
    embed_num_gpu: int | None | _UnsetType = _UNSET,
) -> list[ScoredFact]:
    """Compute hybrid global_importance and role_relevance scores for all candidate facts."""
    if not facts:
        return []

    existing_embs: dict[str, np.ndarray] = {}
    if fact_embeddings:
        for fid, vec in fact_embeddings.items():
            if vec is not None:
                arr = np.asarray(vec, dtype=np.float32).reshape(-1)
                if arr.size > 0:
                    existing_embs[fid] = arr

    focus_topics = [t.strip() for t in role.focus_topics if t.strip()]
    deprioritize = [t.strip() for t in role.deprioritize if t.strip()]
    focus_queries = list(focus_topics)
    if focus_topics:
        composite_role_query = f"{role.name}: {', '.join(focus_topics)}"
        focus_queries.append(composite_role_query)

    focus_vecs: list[np.ndarray] = []
    deprio_vecs: list[np.ndarray] = []

    # Single batched embedding call (zero VRAM thrashing) for any missing facts + role topics.
    if enable_embeddings:
        missing_fact_ids: list[str] = []
        texts_to_embed: list[str] = []

        for fact in facts:
            if fact.id not in existing_embs:
                missing_fact_ids.append(fact.id)
                texts_to_embed.append(fact_to_embedding_text(fact))

        focus_offset = len(texts_to_embed)
        texts_to_embed.extend(focus_queries)

        deprio_offset = len(texts_to_embed)
        texts_to_embed.extend(deprioritize)

        if texts_to_embed:
            raw_vectors = await invoke_embed_batch(
                llm,
                texts_to_embed,
                model=embed_model or settings.embedding_model,
                num_gpu=embed_num_gpu,
            )
            for idx, fid in enumerate(missing_fact_ids):
                existing_embs[fid] = np.asarray(raw_vectors[idx], dtype=np.float32)
            for idx in range(len(focus_queries)):
                focus_vecs.append(np.asarray(raw_vectors[focus_offset + idx], dtype=np.float32))
            for idx in range(len(deprioritize)):
                deprio_vecs.append(np.asarray(raw_vectors[deprio_offset + idx], dtype=np.float32))

    llm_role_scores: dict[str, float] = {}
    if enable_llm_scoring:
        llm_role_scores = await _score_role_relevance_llm(
            facts,
            role,
            llm,
            chat_model=chat_model,
            num_ctx=num_ctx,
            think=think,
            num_gpu=num_gpu,
            num_thread=num_thread,
        )

    w_global_sum = settings.w_heur + settings.w_llm_global
    w_role_sum = settings.w_emb + settings.w_llm_role

    # Precompute raw per-fact similarities so within-meeting relative normalization can run
    # when embeddings are active and >= 3 facts are present.
    raw_signals: list[tuple[bool, float, float, float, float]] = []
    embedded_nets: list[float] = []
    for fact in facts:
        fact_text = fact_to_embedding_text(fact)
        lex_focus = (
            max((_lexical_similarity(fact_text, topic) for topic in focus_topics), default=0.0)
            if focus_topics
            else 0.0
        )
        if enable_embeddings and fact.id in existing_embs:
            f_vec = existing_embs[fact.id]
            max_focus = (
                max((cosine_similarity(f_vec, t_vec) for t_vec in focus_vecs), default=0.0)
                if focus_vecs
                else 0.0
            )
            max_deprio = (
                max((cosine_similarity(f_vec, d_vec) for d_vec in deprio_vecs), default=0.0)
                if deprio_vecs
                else 0.0
            )
            net_signal = max_focus - _deprio_excess_penalty(
                max_deprio, settings.deprioritize_lambda
            )
            embedded_nets.append(net_signal)
            raw_signals.append((True, max_focus, max_deprio, lex_focus, net_signal))
        else:
            max_deprio = (
                max((_lexical_similarity(fact_text, dep) for dep in deprioritize), default=0.0)
                if deprioritize
                else 0.0
            )
            raw_signals.append((False, lex_focus, max_deprio, lex_focus, 0.0))

    rel_ref_min: float | None = None
    rel_spread: float = 0.0
    if enable_embeddings and len(embedded_nets) >= 3:
        raw_min = (
            float(np.percentile(embedded_nets, 10))
            if len(embedded_nets) >= 5
            else min(embedded_nets)
        )
        ref_min = max(_EMB_FOCUS_FLOOR, raw_min)
        ref_max = max(embedded_nets)
        if ref_max - ref_min >= _EMB_REL_MIN_SPREAD:
            rel_ref_min = ref_min
            rel_spread = ref_max - ref_min

    scored: list[ScoredFact] = []
    for fact, (used_emb, max_focus, max_deprio, lex_focus, net_signal) in zip(
        facts, raw_signals, strict=True
    ):
        s_heur = compute_heuristic_global_importance(fact)
        s_llm_global = _clamp01(fact.base_global_importance)
        if w_global_sum > 0.0:
            global_importance = _clamp01(
                (settings.w_heur * s_heur + settings.w_llm_global * s_llm_global) / w_global_sum
            )
        else:
            global_importance = s_heur

        if used_emb:
            rel_norm = (
                _clamp01((net_signal - rel_ref_min) / rel_spread)
                if rel_ref_min is not None and rel_spread > 0.0
                else None
            )
            s_emb = _calibrate_embedding_role_score(
                max_focus,
                max_deprio,
                lex_focus,
                settings.deprioritize_lambda,
                relative_norm=rel_norm,
            )
        else:
            s_emb = _clamp01(max_focus - settings.deprioritize_lambda * max_deprio)

        s_llm_role = llm_role_scores.get(fact.id)
        if enable_llm_scoring and s_llm_role is not None:
            if w_role_sum > 0.0:
                role_relevance = _clamp01(
                    (settings.w_emb * s_emb + settings.w_llm_role * s_llm_role) / w_role_sum
                )
            else:
                role_relevance = s_llm_role
        else:
            role_relevance = s_emb

        scored.append(
            ScoredFact(
                fact=fact,
                global_importance=round(global_importance, 4),
                role_relevance=round(role_relevance, 4),
                heuristic_global=round(s_heur, 4),
                llm_global=round(s_llm_global, 4),
                embedding_role=round(s_emb, 4),
                llm_role=round(s_llm_role, 4) if s_llm_role is not None else None,
                max_focus_sim=round(max_focus, 4),
                max_deprioritize_sim=round(max_deprio, 4),
            )
        )

    return scored
