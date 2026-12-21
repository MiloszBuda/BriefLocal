"""Optional Role Deep Scan: targeted extraction of niche/hidden role-relevant facts."""

from __future__ import annotations

import re

import numpy as np

from backend.app.db.seed import compute_role_hash
from backend.app.llm.client import (
    _UNSET,
    LLMClient,
    _UnsetType,
    invoke_chat_json,
    invoke_embed_batch,
)
from backend.app.models.schemas import Chunk, ExtractedFact, GlossaryTerm, RoleProfile

from .extractor import (
    ChunkExtractionResponse,
    _format_code_range,
    format_glossary_for_prompt,
    parse_chunk_speakers_and_texts,
    postprocess_raw_fact,
)
from .reducer import (
    _RISK_DUPLICATE_COSINE_THRESHOLD,
    _RISK_MIN_SHARED_STEMS,
    _shared_risk_domain_concept_count,
    fact_embedding_text,
    has_numeric_conflict,
    lexical_jaccard,
)

_WORD_RE = re.compile(r"[a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{2,}")


def _unit_vec(vec: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0.0 else arr


def _keyword_chunk_score(chunk_text: str, focus_topics: list[str]) -> float:
    chunk_tokens = set(_WORD_RE.findall(chunk_text.lower()))
    if not chunk_tokens or not focus_topics:
        return 0.0
    topic_tokens = set(_WORD_RE.findall(" ".join(focus_topics).lower()))
    if not topic_tokens:
        return 0.0
    hits = len(chunk_tokens & topic_tokens)
    return hits / max(1, len(topic_tokens))


async def _select_top_k_chunks(
    chunks: list[Chunk],
    chunk_embeddings: dict[int, list[float]],
    role: RoleProfile,
    llm: LLMClient,
    embed_model: str,
    top_k: int,
    enable_embeddings: bool,
    embed_num_gpu: int | None | _UnsetType = _UNSET,
) -> list[Chunk]:
    if not chunks or top_k <= 0:
        return []
    k = min(top_k, len(chunks))

    if enable_embeddings and role.focus_topics:
        missing_chunks = [c for c in chunks if c.chunk_index not in chunk_embeddings]
        batch_texts = [c.text for c in missing_chunks] + list(role.focus_topics)
        batch_embs = await invoke_embed_batch(
            llm,
            batch_texts,
            model=embed_model,
            num_gpu=embed_num_gpu,
        )

        resolved_chunk_embs: dict[int, np.ndarray] = {
            idx: _unit_vec(vec) for idx, vec in chunk_embeddings.items()
        }
        for chunk_obj, emb in zip(missing_chunks, batch_embs[: len(missing_chunks)], strict=True):
            resolved_chunk_embs[chunk_obj.chunk_index] = _unit_vec(emb)

        topic_embs = [_unit_vec(emb) for emb in batch_embs[len(missing_chunks) :]]

        scored: list[tuple[float, int, Chunk]] = []
        for chunk in chunks:
            c_vec = resolved_chunk_embs.get(chunk.chunk_index)
            if c_vec is None or not topic_embs:
                score = 0.0
            else:
                score = max(float(np.dot(c_vec, t_vec)) for t_vec in topic_embs)
            scored.append((score, -chunk.chunk_index, chunk))

        scored.sort(reverse=True)
        return [item[2] for item in scored[:k]]

    # Keyword overlap fallback when embeddings are disabled.
    scored_kw = [
        (_keyword_chunk_score(chunk.text, role.focus_topics), -chunk.chunk_index, chunk)
        for chunk in chunks
    ]
    scored_kw.sort(reverse=True)
    return [item[2] for item in scored_kw[:k]]


def _format_base_facts_summary(base_facts: list[ExtractedFact], max_items: int = 35) -> str:
    if not base_facts:
        return "None."
    lines = []
    for fact in base_facts[:max_items]:
        codes = ",".join(fact.utterance_codes)
        lines.append(f"- [{fact.fact_type}] ({codes}) {fact.content}")
    if len(base_facts) > max_items:
        lines.append(f"... (+{len(base_facts) - max_items} additional base facts)")
    return "\n".join(lines)


def _is_duplicate_of_existing(
    candidate: ExtractedFact,
    existing: list[ExtractedFact],
    threshold: float = 0.80,
) -> bool:
    for item in existing:
        if item.fact_type != candidate.fact_type:
            continue
        if lexical_jaccard(candidate.content, item.content) >= threshold:
            return True
    return False


def _is_semantic_duplicate(
    candidate: ExtractedFact,
    cand_vec: np.ndarray,
    existing: list[tuple[ExtractedFact, np.ndarray]],
    *,
    sim_threshold: float = 0.84,
) -> bool:
    for item, item_vec in existing:
        if item.fact_type != candidate.fact_type:
            continue
        if has_numeric_conflict(candidate, item):
            continue
        sim = float(np.dot(cand_vec, item_vec))
        if candidate.fact_type == "risk":
            if (
                sim >= _RISK_DUPLICATE_COSINE_THRESHOLD
                and _shared_risk_domain_concept_count(candidate, item) >= _RISK_MIN_SHARED_STEMS
            ):
                return True
        elif sim >= sim_threshold:
            return True
    return False


async def run_role_deep_scan(
    chunks: list[Chunk],
    chunk_embeddings: dict[int, list[float]],
    base_facts: list[ExtractedFact],
    role: RoleProfile,
    glossary: list[GlossaryTerm],
    llm: LLMClient,
    embed_model: str,
    chat_model: str,
    num_ctx: int = 4096,
    num_gpu: int | None = None,
    num_thread: int | None = None,
    embed_num_gpu: int | None | _UnsetType = _UNSET,
    top_k: int = 4,
    enable_embeddings: bool = True,
    think: bool | None = None,
    base_fact_embeddings: dict[str, list[float]] | None = None,
) -> list[ExtractedFact]:
    """Scan top-K role-relevant chunks for subtle/niche facts missing from ``base_facts``."""
    selected_chunks = await _select_top_k_chunks(
        chunks=chunks,
        chunk_embeddings=chunk_embeddings,
        role=role,
        llm=llm,
        embed_model=embed_model,
        top_k=top_k,
        enable_embeddings=enable_embeddings,
        embed_num_gpu=embed_num_gpu,
    )
    if not selected_chunks:
        return []

    role_hash = compute_role_hash(role)
    existing_pool = list(base_facts)
    base_summary = _format_base_facts_summary(base_facts)
    glossary_block = format_glossary_for_prompt(glossary)
    focus_str = ", ".join(role.focus_topics)
    deprioritize_str = ", ".join(role.deprioritize) or "None"

    system_prompt = (
        "You are performing a targeted Role Deep Scan on a meeting transcript excerpt.\n"
        "Your ONLY job is to find subtle, niche, or implicit details specifically valuable for "
        "the target role that are NOT already covered by the existing base facts list.\n"
        "Strict rules:\n"
        "- Do NOT repeat facts already present in the base facts list.\n"
        "- Every `content` MUST be a complete, self-contained statement with context — NEVER emit "
        "a bare date, bare number, or bare currency amount.\n"
        "- For any `action_item`, ALWAYS extract `owner` and `deadline` whenever stated (null only "
        "if absent).\n"
        "- Cite ONLY utterance codes verbatim from this chunk.\n"
        "- If nothing new and role-relevant is found, return an empty `facts` list.\n"
        "- Match the transcript language (PL, EN, or mixed Ponglish)."
    )

    deep_facts: list[ExtractedFact] = []
    for chunk in selected_chunks:
        valid_codes = {code.upper() for code in chunk.utterance_codes}
        codes_preview = _format_code_range(chunk.utterance_codes)
        chunk_speakers = parse_chunk_speakers_and_texts(chunk.text)
        user_prompt = (
            f"Target role: {role.name}\n"
            f"Focus topics: {focus_str}\n"
            f"Deprioritize: {deprioritize_str}\n\n"
            f"Domain glossary:\n{glossary_block}\n\n"
            f"Existing base facts (do NOT duplicate):\n{base_summary}\n\n"
            f"Transcript excerpt (Chunk #{chunk.chunk_index}, valid codes: [{codes_preview}]):\n"
            f"{chunk.text}"
        )

        response = await invoke_chat_json(
            llm,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            ChunkExtractionResponse,
            temperature=0.1,
            num_ctx=num_ctx,
            num_gpu=num_gpu,
            num_thread=num_thread,
            model=chat_model,
            think=think,
        )

        for idx, raw in enumerate(response.facts):
            candidate = postprocess_raw_fact(
                raw,
                chunk=chunk,
                idx=idx,
                valid_codes=valid_codes,
                chunk_speakers=chunk_speakers,
                glossary=glossary,
                scope="role_deep_scan",
                role_hash=role_hash,
                id_prefix="deep",
            )
            if candidate is None:
                continue
            if _is_duplicate_of_existing(candidate, existing_pool):
                continue
            existing_pool.append(candidate)
            deep_facts.append(candidate)

    # Semantic cosine deduplication against base_facts and among deep_facts when embeddings exist.
    if enable_embeddings and deep_facts:
        provided_embs = base_fact_embeddings or {}
        missing_base = [f for f in base_facts if f.id not in provided_embs]
        texts_to_embed = [fact_embedding_text(f) for f in missing_base] + [
            fact_embedding_text(f) for f in deep_facts
        ]
        vecs = await invoke_embed_batch(
            llm,
            texts_to_embed,
            model=embed_model,
            num_gpu=embed_num_gpu,
        )
        base_vecs: dict[str, np.ndarray] = {
            fid: _unit_vec(vec) for fid, vec in provided_embs.items() if vec
        }
        m_count = len(missing_base)
        for fact_obj, vec in zip(missing_base, vecs[:m_count], strict=True):
            base_vecs[fact_obj.id] = _unit_vec(vec)

        existing_with_vecs: list[tuple[ExtractedFact, np.ndarray]] = [
            (f, base_vecs[f.id]) for f in base_facts if f.id in base_vecs
        ]
        deduped_deep: list[ExtractedFact] = []
        for cand, raw_vec in zip(deep_facts, vecs[m_count:], strict=True):
            cand_vec = _unit_vec(raw_vec)
            if _is_semantic_duplicate(cand, cand_vec, existing_with_vecs):
                continue
            existing_with_vecs.append((cand, cand_vec))
            deduped_deep.append(cand)
        return deduped_deep

    return deep_facts
