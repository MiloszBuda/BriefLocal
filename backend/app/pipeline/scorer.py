"""Stage 5: Hybrid scoring of extracted facts (global_importance + role_relevance)."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, Field

from backend.app.config import Settings
from backend.app.llm.client import LLMClient
from backend.app.models.schemas import ExtractedFact, RoleProfile

_TOKEN_RE = re.compile(r"[a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]+")
_ROLE_SCORE_BATCH_SIZE = 25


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
    fact_id: str
    role_relevance: float = Field(ge=0.0, le=1.0)


class _BatchRoleScoreResult(BaseModel):
    scores: list[_FactRoleScoreItem] = Field(default_factory=list)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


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
) -> dict[str, float]:
    """Batched LLM role-relevance scoring returning ``fact_id -> score`` in [0, 1]."""
    scores: dict[str, float] = {}
    if not facts:
        return scores

    focus_str = ", ".join(role.focus_topics) or "(none)"
    deprio_str = ", ".join(role.deprioritize) or "(none)"

    for start in range(0, len(facts), _ROLE_SCORE_BATCH_SIZE):
        batch = facts[start : start + _ROLE_SCORE_BATCH_SIZE]
        lines = [
            f"- id={f.id} | type={f.fact_type} | tags={','.join(f.topic_tags)} | {f.content}"
            for f in batch
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    "You score meeting facts for relevance to a specific reader role. "
                    "Return JSON with a `scores` list containing `{fact_id, role_relevance}` "
                    "for every provided fact id, with `role_relevance` in [0.0, 1.0]. "
                    "Give high scores (0.75-1.0) to facts matching focus topics and low scores "
                    "(0.0-0.3) to deprioritized topics."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Role: {role.name}\n"
                    f"Focus topics: {focus_str}\n"
                    f"Deprioritize: {deprio_str}\n\n"
                    "Facts:\n" + "\n".join(lines)
                ),
            },
        ]
        result = await llm.chat_json(
            messages,
            _BatchRoleScoreResult,
            temperature=0.05,
            num_ctx=num_ctx,
            model=chat_model,
            think=think,
        )
        valid_ids = {f.id for f in batch}
        for item in result.scores:
            if item.fact_id in valid_ids:
                scores[item.fact_id] = _clamp01(item.role_relevance)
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
        texts_to_embed.extend(focus_topics)

        deprio_offset = len(texts_to_embed)
        texts_to_embed.extend(deprioritize)

        if texts_to_embed:
            raw_vectors = await llm.embed_batch(
                texts_to_embed,
                model=embed_model or settings.embedding_model,
            )
            for idx, fid in enumerate(missing_fact_ids):
                existing_embs[fid] = np.asarray(raw_vectors[idx], dtype=np.float32)
            for idx in range(len(focus_topics)):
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
        )

    w_global_sum = settings.w_heur + settings.w_llm_global
    w_role_sum = settings.w_emb + settings.w_llm_role

    scored: list[ScoredFact] = []
    for fact in facts:
        s_heur = compute_heuristic_global_importance(fact)
        s_llm_global = _clamp01(fact.base_global_importance)
        if w_global_sum > 0.0:
            global_importance = _clamp01(
                (settings.w_heur * s_heur + settings.w_llm_global * s_llm_global) / w_global_sum
            )
        else:
            global_importance = s_heur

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
            s_emb = _clamp01(max_focus - settings.deprioritize_lambda * max_deprio)
        else:
            fact_text = fact_to_embedding_text(fact)
            max_focus = (
                max((_lexical_similarity(fact_text, topic) for topic in focus_topics), default=0.0)
                if focus_topics
                else 0.0
            )
            max_deprio = (
                max((_lexical_similarity(fact_text, dep) for dep in deprioritize), default=0.0)
                if deprioritize
                else 0.0
            )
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
