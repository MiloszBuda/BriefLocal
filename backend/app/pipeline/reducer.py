"""Stage 4 (Reduce): Batched embedding, semantic clustering, and duplicate fact merging."""

from __future__ import annotations

import re

import numpy as np
from pydantic import BaseModel, Field

from backend.app.llm.client import LLMClient, LLMError
from backend.app.models.schemas import ExtractedFact, FactType

_TOKEN_RE = re.compile(r"[a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{2,}")

# Fact types that may safely merge only when semantically near-identical.
_COMPATIBLE_TYPE_PAIRS: frozenset[frozenset[FactType]] = frozenset(
    {
        frozenset({"metric", "discussion_point"}),
        frozenset({"risk", "open_question"}),
    }
)


class MergedFactResponse(BaseModel):
    """Structured response for LLM-assisted merging of a duplicate fact cluster."""

    content: str = Field(min_length=1)
    owner: str | None = None
    deadline: str | None = None
    topic_tags: list[str] = Field(default_factory=list)
    quote: str = ""


def fact_embedding_text(fact: ExtractedFact) -> str:
    """Build a compact canonical string representing a fact for embedding."""
    parts = [f"{fact.fact_type}: {fact.content}"]
    if fact.owner:
        parts.append(f"owner: {fact.owner}")
    if fact.deadline:
        parts.append(f"deadline: {fact.deadline}")
    if fact.topic_tags:
        parts.append(f"tags: {', '.join(fact.topic_tags)}")
    return " | ".join(parts)


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def lexical_jaccard(text_a: str, text_b: str) -> float:
    """Compute token Jaccard similarity as an offline ablation fallback without embeddings."""
    toks_a = _tokenize(text_a)
    toks_b = _tokenize(text_b)
    if not toks_a and not toks_b:
        return 1.0
    if not toks_a or not toks_b:
        return 0.0
    return len(toks_a & toks_b) / len(toks_a | toks_b)


def _are_types_compatible(
    type_a: FactType,
    type_b: FactType,
    similarity: float,
    auto_merge_threshold: float,
) -> bool:
    if type_a == type_b:
        return True
    if frozenset({type_a, type_b}) in _COMPATIBLE_TYPE_PAIRS:
        return similarity >= auto_merge_threshold
    return False


def _normalize_matrix(vectors: list[list[float]]) -> np.ndarray:
    mat = np.asarray(vectors, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return mat / norms


def _union_utterance_codes(cluster: list[ExtractedFact]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for fact in cluster:
        for code in fact.utterance_codes:
            if code not in seen:
                seen.add(code)
                ordered.append(code)
    return sorted(ordered)


def _union_topic_tags(
    cluster: list[ExtractedFact],
    extra_tags: list[str] | None = None,
) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    all_tags = [tag for fact in cluster for tag in fact.topic_tags]
    if extra_tags:
        all_tags.extend(extra_tags)
    for tag in all_tags:
        clean = tag.strip()
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            merged.append(clean)
    return merged


def _pick_representative_fact(cluster: list[ExtractedFact]) -> ExtractedFact:
    return max(
        cluster,
        key=lambda f: (
            f.base_global_importance,
            int(bool(f.owner)) + int(bool(f.deadline)),
            len(f.content),
        ),
    )


def _deterministic_merge(cluster: list[ExtractedFact]) -> ExtractedFact:
    rep = _pick_representative_fact(cluster)
    longest_content = max(cluster, key=lambda f: len(f.content)).content
    owner = rep.owner or next((f.owner for f in cluster if f.owner), None)
    deadline = rep.deadline or next((f.deadline for f in cluster if f.deadline), None)
    quote = rep.quote or next((f.quote for f in cluster if f.quote), "")
    scope = "base" if any(f.scope == "base" for f in cluster) else rep.scope
    role_hash = None if scope == "base" else rep.role_hash

    return ExtractedFact(
        id=rep.id,
        scope=scope,
        role_hash=role_hash,
        fact_type=rep.fact_type,
        content=longest_content,
        owner=owner,
        deadline=deadline,
        topic_tags=_union_topic_tags(cluster),
        utterance_codes=_union_utterance_codes(cluster),
        quote=quote,
        base_global_importance=max(f.base_global_importance for f in cluster),
    )


async def _llm_merge_cluster(
    cluster: list[ExtractedFact],
    llm: LLMClient,
    chat_model: str,
) -> ExtractedFact:
    rep = _pick_representative_fact(cluster)
    items_desc = "\n".join(
        f"- [{f.fact_type}] content={f.content!r}, owner={f.owner!r}, "
        f"deadline={f.deadline!r}, codes={f.utterance_codes}, quote={f.quote!r}"
        for f in cluster
    )
    system_prompt = (
        "You merge duplicate extracted meeting facts into a single concise, accurate fact.\n"
        "Preserve all concrete details (numbers, owners, deadlines) without inventing anything.\n"
        "Keep the same language as the input facts."
    )
    user_prompt = (
        f"Merge these duplicate facts of type `{rep.fact_type}` into one canonical fact:\n"
        f"{items_desc}"
    )

    try:
        merged = await llm.chat_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            MergedFactResponse,
            temperature=0.0,
            model=chat_model,
        )
    except LLMError:
        return _deterministic_merge(cluster)

    fallback = _deterministic_merge(cluster)
    clean_owner = merged.owner.strip() if merged.owner and merged.owner.strip() else fallback.owner
    clean_deadline = (
        merged.deadline.strip()
        if merged.deadline and merged.deadline.strip()
        else fallback.deadline
    )
    clean_quote = merged.quote.strip() or fallback.quote

    return ExtractedFact(
        id=fallback.id,
        scope=fallback.scope,
        role_hash=fallback.role_hash,
        fact_type=fallback.fact_type,
        content=merged.content.strip() or fallback.content,
        owner=clean_owner,
        deadline=clean_deadline,
        topic_tags=_union_topic_tags(cluster, merged.topic_tags),
        utterance_codes=fallback.utterance_codes,
        quote=clean_quote,
        base_global_importance=fallback.base_global_importance,
    )


async def reduce_and_deduplicate_facts(
    facts: list[ExtractedFact],
    llm: LLMClient,
    embed_model: str,
    chat_model: str,
    enable_embeddings: bool = True,
    sim_threshold: float = 0.84,
    auto_merge_threshold: float = 0.93,
) -> tuple[list[ExtractedFact], dict[str, list[float]]]:
    """Embed extracted facts in one batch, cluster duplicates, and merge clusters.

    Returns ``(reduced_facts, embeddings_by_fact_id)``. When ``enable_embeddings=False``,
    falls back to lexical Jaccard similarity and returns an empty embeddings dict.
    """
    if not facts:
        return [], {}

    n = len(facts)
    norm_mat: np.ndarray | None = None
    sim_matrix = np.zeros((n, n), dtype=np.float64)

    if enable_embeddings:
        texts = [fact_embedding_text(fact) for fact in facts]
        raw_embeddings = await llm.embed_batch(texts, model=embed_model)
        norm_mat = _normalize_matrix(raw_embeddings)
        sim_matrix = norm_mat @ norm_mat.T
    else:
        for i in range(n):
            sim_matrix[i, i] = 1.0
            for j in range(i + 1, n):
                score = lexical_jaccard(facts[i].content, facts[j].content)
                sim_matrix[i, j] = score
                sim_matrix[j, i] = score

    # Union-Find clustering for compatible pairs meeting sim_threshold.
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    linked_sims: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            sim = float(sim_matrix[i, j])
            if sim >= sim_threshold and _are_types_compatible(
                facts[i].fact_type,
                facts[j].fact_type,
                sim,
                auto_merge_threshold,
            ):
                union(i, j)
                linked_sims[(i, j)] = sim

    clusters_by_root: dict[int, list[int]] = {}
    for idx in range(n):
        root = find(idx)
        clusters_by_root.setdefault(root, []).append(idx)

    reduced_facts: list[ExtractedFact] = []
    embeddings_out: dict[str, list[float]] = {}

    for indices in clusters_by_root.values():
        cluster_facts = [facts[i] for i in indices]
        if len(indices) == 1:
            merged_fact = cluster_facts[0]
        else:
            edge_sims = [
                linked_sims[(a, b)]
                for pos, a in enumerate(indices)
                for b in indices[pos + 1 :]
                if (a, b) in linked_sims
            ]
            min_edge_sim = min(edge_sims) if edge_sims else 1.0
            if min_edge_sim >= auto_merge_threshold:
                merged_fact = _deterministic_merge(cluster_facts)
            else:
                merged_fact = await _llm_merge_cluster(
                    cluster=cluster_facts,
                    llm=llm,
                    chat_model=chat_model,
                )

        reduced_facts.append(merged_fact)

        if norm_mat is not None:
            mean_vec = norm_mat[indices].mean(axis=0)
            norm = float(np.linalg.norm(mean_vec))
            if norm > 0.0:
                mean_vec = mean_vec / norm
            embeddings_out[merged_fact.id] = [float(x) for x in mean_vec]

    return reduced_facts, embeddings_out
