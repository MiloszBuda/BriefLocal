"""Evaluation metrics and aggregation helpers for meeting minutes benchmarks."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from backend.app.db.seed import PRESET_ROLES
from backend.app.models.schemas import ActionItem, BulletItem, MinutesDocument, Utterance

LEXICAL_MATCH_THRESHOLD: float = 0.35
EMBEDDING_MATCH_THRESHOLD: float = 0.68
_PRESET_ALWAYS_INCLUDE: dict[str, frozenset[str]] = {
    role.id: frozenset(role.always_include) for role in PRESET_ROLES
}

_WORD_RE = re.compile(r"[a-z0-9ąćęłńóśźż]+")
_POLISH_FOLD_TABLE = str.maketrans(
    {
        "ą": "a",
        "ć": "c",
        "ę": "e",
        "ł": "l",
        "ń": "n",
        "ó": "o",
        "ś": "s",
        "ź": "z",
        "ż": "z",
    }
)
_MATCH_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "are",
        "was",
        "were",
        "will",
        "have",
        "has",
        "had",
        "not",
        "but",
        "all",
        "our",
        "their",
        "nie",
        "tak",
        "dla",
        "oraz",
        "jest",
        "bedzie",
        "mamy",
        "tego",
        "tym",
        "przez",
        "przed",
        "przy",
        "nad",
        "pod",
        "jako",
        "ze",
        "sie",
        "na",
        "do",
        "od",
        "po",
        "za",
        "we",
        "to",
        "in",
        "of",
        "on",
        "by",
        "as",
        "at",
        "or",
        "an",
        "be",
    }
)


@dataclass
class RunEvalMetrics:
    """Computed evaluation metrics for a single ``(meeting, role, variant, model)`` run."""

    meeting_id: str
    language: str
    role_id: str
    variant: str
    model_label: str
    decision_recall: float = 0.0
    decision_precision: float = 0.0
    decision_f1: float = 0.0
    action_item_recall: float = 0.0
    action_owner_accuracy: float | None = None
    action_deadline_accuracy: float | None = None
    risk_recall: float = 0.0
    risk_recall_eligible: float | None = None
    role_personalization_lift: float = 0.0
    role_ndcg_at_k: float = 0.0
    grounding_rate: float = 0.0
    hallucination_rate: float = 0.0
    dropped_unsupported_count: int = 0
    total_bullets: int = 0
    latency_sec: float = 0.0
    llm_calls: int = 0
    embed_calls: int = 0
    stage_latencies: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fold_text(text: str) -> str:
    """Lowercase and fold Polish/Latin diacritics to ASCII for robust matching."""
    lowered = text.lower().translate(_POLISH_FOLD_TABLE)
    decomposed = unicodedata.normalize("NFKD", lowered)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str) -> set[str]:
    """Extract normalized content tokens (length >= 2, excluding common stopwords)."""
    folded = fold_text(text)
    return {
        tok
        for tok in _WORD_RE.findall(folded)
        if len(tok) >= 2 and tok not in _MATCH_STOPWORDS
    }


def cosine_similarity(
    vec_a: Sequence[float] | np.ndarray,
    vec_b: Sequence[float] | np.ndarray,
) -> float:
    """Compute cosine similarity between two numeric vectors (0.0 if either is zero)."""
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _keyword_recall(pred_folded: str, pred_tokens: set[str], keywords: Sequence[str]) -> float:
    cleaned_kws = [fold_text(kw).strip() for kw in keywords if kw and kw.strip()]
    if not cleaned_kws:
        return 0.0
    hits = 0
    for kw in cleaned_kws:
        if kw in pred_folded:
            hits += 1
            continue
        kw_tokens = tokenize(kw)
        if kw_tokens and kw_tokens.issubset(pred_tokens):
            hits += 1
            continue
        # Stem-prefix match for Polish inflected forms (e.g. "migracja" vs "migracje")
        if len(kw) >= 5 and any(
            pt.startswith(kw[:5]) or kw.startswith(pt[:5])
            for pt in pred_tokens
            if len(pt) >= 5
        ):
            hits += 1
    return hits / len(cleaned_kws)


def lexical_similarity(
    pred_text: str,
    gold_text: str,
    keywords: Sequence[str] | None = None,
) -> float:
    """Deterministic normalized token + keyword similarity in ``[0.0, 1.0]``."""
    pred_folded = fold_text(pred_text)
    gold_folded = fold_text(gold_text)
    if not pred_folded.strip() or not gold_folded.strip():
        return 0.0
    if pred_folded.strip() == gold_folded.strip():
        return 1.0

    pred_tokens = tokenize(pred_text)
    gold_tokens = tokenize(gold_text)

    if pred_tokens and gold_tokens:
        # Exact + 5-char stem overlap for Polish inflection resilience
        matched_gold = 0
        for gt in gold_tokens:
            if gt in pred_tokens:
                matched_gold += 1
            elif len(gt) >= 5 and any(
                pt.startswith(gt[:5]) or gt.startswith(pt[:5])
                for pt in pred_tokens
                if len(pt) >= 5
            ):
                matched_gold += 1
        token_recall = matched_gold / len(gold_tokens)
        union_size = len(pred_tokens | gold_tokens)
        jaccard = matched_gold / union_size if union_size > 0 else 0.0
        dice = (2.0 * matched_gold) / (len(pred_tokens) + len(gold_tokens))
        lex_score = max(jaccard, 0.70 * dice + 0.30 * token_recall)
    else:
        lex_score = 0.0

    if keywords:
        kw_rec = _keyword_recall(pred_folded, pred_tokens, keywords)
        return min(1.0, max(lex_score, 0.35 * lex_score + 0.65 * kw_rec))

    return min(1.0, lex_score)


def semantic_match_score(
    pred_text: str,
    gold_text: str,
    *,
    keywords: Sequence[str] | None = None,
    pred_embedding: Sequence[float] | np.ndarray | None = None,
    gold_embedding: Sequence[float] | np.ndarray | None = None,
    embedding_threshold: float = EMBEDDING_MATCH_THRESHOLD,
) -> float:
    """Compute similarity using calibrated ``bge-m3`` cosine, else lexical/keyword score.

    Dense multilingual embeddings (e.g. ``bge-m3``) exhibit cosine anisotropy where unrelated
    sentences routinely score ``~0.44–0.46``. Embedding similarity therefore contributes only
    when ``cos >= embedding_threshold`` (default ``0.68``); below that floor, matching falls
    back cleanly to lexical/keyword similarity (default threshold ``0.35``).
    """
    lex = lexical_similarity(pred_text, gold_text, keywords=keywords)
    if pred_embedding is not None and gold_embedding is not None:
        cos = max(0.0, cosine_similarity(pred_embedding, gold_embedding))
        if cos >= embedding_threshold:
            return min(1.0, max(cos, 0.60 * cos + 0.40 * lex, lex))
    return lex


def greedy_bipartite_match(
    pred_count: int,
    gold_count: int,
    score_fn: Callable[[int, int], float],
    threshold: float = 0.35,
) -> list[tuple[int, int, float]]:
    """Greedy 1-to-1 matching between predicted and gold items above *threshold*."""
    if pred_count == 0 or gold_count == 0:
        return []

    candidates: list[tuple[float, int, int]] = []
    for p_idx in range(pred_count):
        for g_idx in range(gold_count):
            score = score_fn(p_idx, g_idx)
            if score >= threshold:
                candidates.append((score, p_idx, g_idx))

    candidates.sort(key=lambda item: item[0], reverse=True)
    used_preds: set[int] = set()
    used_golds: set[int] = set()
    matches: list[tuple[int, int, float]] = []

    for score, p_idx, g_idx in candidates:
        if p_idx in used_preds or g_idx in used_golds:
            continue
        used_preds.add(p_idx)
        used_golds.add(g_idx)
        matches.append((p_idx, g_idx, score))

    return matches


def _dedupe_bullets(bullets: Sequence[BulletItem]) -> list[BulletItem]:
    seen: set[str] = set()
    result: list[BulletItem] = []
    for b in bullets:
        key = fold_text(b.text).strip()
        if not key:
            continue
        if key not in seen:
            seen.add(key)
            result.append(b)
    return result


def collect_ranked_bullets(doc: MinutesDocument) -> list[BulletItem]:
    """Return all unique bullets in presentation order (``for_you`` ranked highest)."""
    ordered: list[BulletItem] = [
        *doc.for_you,
        *doc.decisions,
        *doc.action_items,
        *doc.risks_and_questions,
        *doc.other_topics,
    ]
    return _dedupe_bullets(ordered)


def _match_owner(pred_item: ActionItem | BulletItem, gold_owner: str) -> bool:
    gold_folded = fold_text(gold_owner).strip()
    if not gold_folded or gold_folded == "unassigned":
        return True
    gold_parts = [p for p in _WORD_RE.findall(gold_folded) if len(p) >= 3]
    if not gold_parts:
        return True

    pred_owner = getattr(pred_item, "owner", None) or ""
    haystack = fold_text(f"{pred_owner} {pred_item.text}")
    if gold_folded in haystack:
        return True
    # First-name or last-name match (including Polish inflected first names like "Krzysztofowi")
    haystack_tokens = set(_WORD_RE.findall(haystack))
    for part in gold_parts:
        if part in haystack_tokens:
            return True
        if len(part) >= 5 and any(ht.startswith(part[:5]) for ht in haystack_tokens):
            return True
    return False


def _match_deadline(pred_item: ActionItem | BulletItem, gold_deadline: str) -> bool:
    gold_folded = fold_text(gold_deadline).strip()
    if not gold_folded:
        return True
    pred_deadline = getattr(pred_item, "deadline", None) or ""
    haystack = fold_text(f"{pred_deadline} {pred_item.text}")
    if gold_folded in haystack:
        return True
    gold_tokens = [t for t in _WORD_RE.findall(gold_folded) if len(t) >= 2]
    if not gold_tokens:
        return True
    haystack_tokens = set(_WORD_RE.findall(haystack))
    hits = sum(
        1
        for gt in gold_tokens
        if gt in haystack_tokens
        or (len(gt) >= 4 and any(ht.startswith(gt[:4]) for ht in haystack_tokens))
    )
    return (hits / len(gold_tokens)) >= 0.5


def compute_role_ndcg_at_k(
    doc: MinutesDocument,
    role_gold_entry: Mapping[str, Sequence[str]],
    *,
    k: int = 10,
    embeddings: Mapping[str, Sequence[float]] | None = None,
    match_threshold: float = LEXICAL_MATCH_THRESHOLD,
    embedding_threshold: float = EMBEDDING_MATCH_THRESHOLD,
) -> float:
    """Compute NDCG@K measuring how highly a role's ``must_surface`` items rank."""
    must_surface = [s for s in role_gold_entry.get("must_surface", []) if s and s.strip()]
    low_priority = [s for s in role_gold_entry.get("low_priority", []) if s and s.strip()]
    if not must_surface:
        return 1.0

    ranked = collect_ranked_bullets(doc)[:k]
    if not ranked:
        return 0.0

    effective_emb_threshold = max(embedding_threshold, match_threshold)
    used_must: set[int] = set()
    gains: list[float] = []

    for bullet in ranked:
        b_emb = embeddings.get(bullet.text) if embeddings else None

        best_must_idx = -1
        best_must_score = 0.0
        for idx, target in enumerate(must_surface):
            if idx in used_must:
                continue
            t_emb = embeddings.get(target) if embeddings else None
            score = semantic_match_score(
                bullet.text,
                target,
                pred_embedding=b_emb,
                gold_embedding=t_emb,
                embedding_threshold=effective_emb_threshold,
            )
            if score > best_must_score:
                best_must_score = score
                best_must_idx = idx

        best_low_score = 0.0
        for low_item in low_priority:
            l_emb = embeddings.get(low_item) if embeddings else None
            score = semantic_match_score(
                bullet.text,
                low_item,
                pred_embedding=b_emb,
                gold_embedding=l_emb,
                embedding_threshold=effective_emb_threshold,
            )
            if score > best_low_score:
                best_low_score = score

        if (
            best_must_idx >= 0
            and best_must_score >= match_threshold
            and best_must_score >= best_low_score
        ):
            gains.append(2.0)
            used_must.add(best_must_idx)
        else:
            gains.append(0.0)

    dcg = sum(
        ((2.0**rel) - 1.0) / math.log2(rank + 1)
        for rank, rel in enumerate(gains, start=1)
    )
    ideal_count = min(k, len(must_surface))
    idcg = sum(
        ((2.0**2.0) - 1.0) / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )
    return dcg / idcg if idcg > 0.0 else 0.0


def compute_role_personalization_lift(
    target_doc: MinutesDocument,
    role_gold_entry: Mapping[str, Sequence[str]],
    *,
    contrasting_docs: Sequence[MinutesDocument] | None = None,
    k: int = 10,
    embeddings: Mapping[str, Sequence[float]] | None = None,
    match_threshold: float = LEXICAL_MATCH_THRESHOLD,
    embedding_threshold: float = EMBEDDING_MATCH_THRESHOLD,
) -> float:
    """Compute role personalization lift.

    When *contrasting_docs* (other roles generated for the same meeting/variant/model) are
    provided, returns ``NDCG@K(target_doc, target_role) - mean(NDCG@K(other_doc, target_role))``.
    Otherwise, returns ``must_surface_hit_rate_in_top_k - low_priority_hit_rate_in_top_k``.
    """
    effective_emb_threshold = max(embedding_threshold, match_threshold)
    own_ndcg = compute_role_ndcg_at_k(
        target_doc,
        role_gold_entry,
        k=k,
        embeddings=embeddings,
        match_threshold=match_threshold,
        embedding_threshold=effective_emb_threshold,
    )
    if contrasting_docs:
        other_scores = [
            compute_role_ndcg_at_k(
                other_doc,
                role_gold_entry,
                k=k,
                embeddings=embeddings,
                match_threshold=match_threshold,
                embedding_threshold=effective_emb_threshold,
            )
            for other_doc in contrasting_docs
        ]
        mean_other = sum(other_scores) / len(other_scores)
        return own_ndcg - mean_other

    # Single-doc fallback: must-surface rate minus low-priority contamination in top-K
    must_surface = list(role_gold_entry.get("must_surface", []))
    low_priority = list(role_gold_entry.get("low_priority", []))
    ranked = collect_ranked_bullets(target_doc)[:k]
    if not ranked:
        return 0.0

    def _hit_rate(targets: Sequence[str]) -> float:
        if not targets:
            return 0.0
        matches = greedy_bipartite_match(
            len(ranked),
            len(targets),
            lambda p, g: semantic_match_score(
                ranked[p].text,
                targets[g],
                pred_embedding=embeddings.get(ranked[p].text) if embeddings else None,
                gold_embedding=embeddings.get(targets[g]) if embeddings else None,
                embedding_threshold=effective_emb_threshold,
            ),
            threshold=match_threshold,
        )
        return len(matches) / len(targets)

    return _hit_rate(must_surface) - _hit_rate(low_priority)


def _role_includes_risks(
    role_id: str,
    role_always_include: Sequence[str] | None = None,
) -> bool:
    """Return True when the role keeps ``risk`` in ``always_include``."""
    if role_always_include is not None:
        return "risk" in {str(item).strip().lower() for item in role_always_include}
    preset_types = _PRESET_ALWAYS_INCLUDE.get(role_id)
    if preset_types is not None:
        return "risk" in preset_types
    return True


def evaluate_minutes_run(
    doc: MinutesDocument,
    gold: Mapping[str, Any],
    *,
    role_id: str,
    variant: str,
    model_label: str,
    run_metrics: Mapping[str, Any] | None = None,
    latency_sec: float = 0.0,
    llm_calls: int = 0,
    embed_calls: int = 0,
    contrasting_docs: Sequence[MinutesDocument] | None = None,
    embeddings: Mapping[str, Sequence[float]] | None = None,
    match_threshold: float = LEXICAL_MATCH_THRESHOLD,
    embedding_threshold: float = EMBEDDING_MATCH_THRESHOLD,
    ndcg_k: int = 10,
    role_always_include: Sequence[str] | None = None,
    utterances: Sequence[Utterance] | None = None,
) -> RunEvalMetrics:
    """Evaluate a generated ``MinutesDocument`` against a dataset's ``gold.json``."""
    run_metrics = run_metrics or {}
    effective_emb_threshold = max(embedding_threshold, match_threshold)

    # Ensure Stage-1 deterministic grounding parity if an unverified document is evaluated
    # with source utterances available.
    eval_doc = doc
    if utterances is not None:
        initial_bullets = collect_ranked_bullets(doc)
        if any(b.verification_status == "unverified" for b in initial_bullets):
            from backend.app.pipeline.verifier import ground_and_verify_deterministic

            eval_doc, _ = ground_and_verify_deterministic(
                doc,
                utterances,
                strict_verification=False,
            )

    # 1. Decisions (Precision / Recall / F1)
    gold_decisions: list[dict[str, Any]] = list(gold.get("gold_decisions", []))
    pred_decisions = _dedupe_bullets(
        [*eval_doc.decisions, *(b for b in eval_doc.for_you if b.fact_type == "decision")]
    )
    dec_matches = greedy_bipartite_match(
        len(pred_decisions),
        len(gold_decisions),
        lambda p, g: semantic_match_score(
            pred_decisions[p].text,
            str(gold_decisions[g].get("text", "")),
            keywords=gold_decisions[g].get("keywords"),
            pred_embedding=embeddings.get(pred_decisions[p].text) if embeddings else None,
            gold_embedding=(
                embeddings.get(str(gold_decisions[g].get("text", ""))) if embeddings else None
            ),
            embedding_threshold=effective_emb_threshold,
        ),
        threshold=match_threshold,
    )
    if gold_decisions:
        dec_recall = len(dec_matches) / len(gold_decisions)
    else:
        dec_recall = 1.0
    if pred_decisions:
        dec_precision = len(dec_matches) / len(pred_decisions)
    else:
        dec_precision = 1.0 if not gold_decisions else 0.0
    dec_f1 = (
        (2.0 * dec_precision * dec_recall) / (dec_precision + dec_recall)
        if (dec_precision + dec_recall) > 0.0
        else 0.0
    )

    # 2. Action Items (Recall, Owner Accuracy, Deadline Accuracy)
    gold_actions: list[dict[str, Any]] = list(gold.get("gold_action_items", []))
    pred_actions: list[ActionItem | BulletItem] = list(eval_doc.action_items)
    seen_action_texts = {fold_text(a.task or a.text).strip() for a in eval_doc.action_items}
    for b in eval_doc.for_you:
        if b.fact_type == "action_item":
            key = fold_text(b.text).strip()
            if key and key not in seen_action_texts:
                seen_action_texts.add(key)
                pred_actions.append(b)

    def _action_text(item: ActionItem | BulletItem) -> str:
        if isinstance(item, ActionItem):
            return f"{item.task} {item.text}".strip() if item.task else item.text
        return item.text

    act_matches = greedy_bipartite_match(
        len(pred_actions),
        len(gold_actions),
        lambda p, g: semantic_match_score(
            _action_text(pred_actions[p]),
            str(gold_actions[g].get("task", "")),
            keywords=gold_actions[g].get("keywords"),
            pred_embedding=embeddings.get(_action_text(pred_actions[p])) if embeddings else None,
            gold_embedding=(
                embeddings.get(str(gold_actions[g].get("task", ""))) if embeddings else None
            ),
            embedding_threshold=effective_emb_threshold,
        ),
        threshold=match_threshold,
    )
    act_recall = len(act_matches) / len(gold_actions) if gold_actions else 1.0

    owner_eligible = 0
    owner_hits = 0
    deadline_eligible = 0
    deadline_hits = 0
    for p_idx, g_idx, _ in act_matches:
        gold_act = gold_actions[g_idx]
        pred_act = pred_actions[p_idx]
        gold_owner = str(gold_act.get("owner") or "").strip()
        if gold_owner and gold_owner.lower() != "unassigned":
            owner_eligible += 1
            if _match_owner(pred_act, gold_owner):
                owner_hits += 1
        gold_deadline = gold_act.get("deadline")
        if gold_deadline is not None and str(gold_deadline).strip():
            deadline_eligible += 1
            if _match_deadline(pred_act, str(gold_deadline)):
                deadline_hits += 1

    owner_acc: float | None = (
        round(owner_hits / owner_eligible, 4) if owner_eligible > 0 else None
    )
    deadline_acc: float | None = (
        round(deadline_hits / deadline_eligible, 4) if deadline_eligible > 0 else None
    )

    # 3. Risks (Recall + role-aware eligible recall)
    gold_risks: list[dict[str, Any]] = list(gold.get("gold_risks", []))
    pred_risks = _dedupe_bullets(
        [*eval_doc.risks_and_questions, *(b for b in eval_doc.for_you if b.fact_type == "risk")]
    )
    risk_matches = greedy_bipartite_match(
        len(pred_risks),
        len(gold_risks),
        lambda p, g: semantic_match_score(
            pred_risks[p].text,
            str(gold_risks[g].get("text", "")),
            keywords=gold_risks[g].get("keywords"),
            pred_embedding=embeddings.get(pred_risks[p].text) if embeddings else None,
            gold_embedding=(
                embeddings.get(str(gold_risks[g].get("text", ""))) if embeddings else None
            ),
            embedding_threshold=effective_emb_threshold,
        ),
        threshold=match_threshold,
    )
    risk_recall = len(risk_matches) / len(gold_risks) if gold_risks else 1.0
    risk_recall_eligible: float | None = (
        round(risk_recall, 4)
        if _role_includes_risks(role_id, role_always_include=role_always_include)
        else None
    )

    # 4. Role Personalization (NDCG@K & Lift)
    role_gold_map: Mapping[str, Any] = gold.get("role_gold", {})
    role_gold_entry = role_gold_map.get(role_id, {})
    role_ndcg = compute_role_ndcg_at_k(
        eval_doc,
        role_gold_entry,
        k=ndcg_k,
        embeddings=embeddings,
        match_threshold=match_threshold,
        embedding_threshold=effective_emb_threshold,
    )
    role_lift = compute_role_personalization_lift(
        eval_doc,
        role_gold_entry,
        contrasting_docs=contrasting_docs,
        k=ndcg_k,
        embeddings=embeddings,
        match_threshold=match_threshold,
        embedding_threshold=effective_emb_threshold,
    )

    # 5. Grounding & Hallucination Rate
    all_bullets = collect_ranked_bullets(eval_doc)
    total_bullets = len(all_bullets)
    dropped_unsupported = int(run_metrics.get("dropped_unsupported_count", 0) or 0)
    supported_grounded = sum(
        1
        for b in all_bullets
        if bool(b.source_spans) and b.verification_status == "supported"
    )
    unsupported_count = sum(
        1
        for b in all_bullets
        if b.verification_status == "unsupported" or not b.source_spans
    )
    grounding_rate = supported_grounded / total_bullets if total_bullets > 0 else 0.0
    halluc_denom = total_bullets + dropped_unsupported
    hallucination_rate = (
        (unsupported_count + dropped_unsupported) / halluc_denom if halluc_denom > 0 else 0.0
    )

    raw_stage_sec = run_metrics.get("stage_latencies")
    raw_stage_ms = run_metrics.get("stage_latencies_ms")
    if isinstance(raw_stage_sec, Mapping) and raw_stage_sec:
        stage_latencies = {
            str(k): round(float(v), 4)
            for k, v in raw_stage_sec.items()
            if isinstance(v, (int, float))
        }
    elif isinstance(raw_stage_ms, Mapping) and raw_stage_ms:
        stage_latencies = {
            str(k): round(float(v) / 1000.0, 4)
            for k, v in raw_stage_ms.items()
            if isinstance(v, (int, float))
        }
    else:
        stage_latencies = {}
    resolved_llm_calls = llm_calls or int(run_metrics.get("llm_calls", 0) or 0)

    return RunEvalMetrics(
        meeting_id=str(gold.get("meeting_id", "")),
        language=str(gold.get("language", "en")),
        role_id=role_id,
        variant=variant,
        model_label=model_label,
        decision_recall=round(dec_recall, 4),
        decision_precision=round(dec_precision, 4),
        decision_f1=round(dec_f1, 4),
        action_item_recall=round(act_recall, 4),
        action_owner_accuracy=owner_acc,
        action_deadline_accuracy=deadline_acc,
        risk_recall=round(risk_recall, 4),
        risk_recall_eligible=risk_recall_eligible,
        role_personalization_lift=round(role_lift, 4),
        role_ndcg_at_k=round(role_ndcg, 4),
        grounding_rate=round(grounding_rate, 4),
        hallucination_rate=round(hallucination_rate, 4),
        dropped_unsupported_count=dropped_unsupported,
        total_bullets=total_bullets,
        latency_sec=round(float(latency_sec), 4),
        llm_calls=resolved_llm_calls,
        embed_calls=embed_calls,
        stage_latencies=stage_latencies,
    )


def update_cross_role_lifts(
    results: list[RunEvalMetrics],
    docs_by_key: Mapping[tuple[str, str, str, str], MinutesDocument],
    gold_by_meeting: Mapping[str, Mapping[str, Any]],
    *,
    embeddings: Mapping[str, Sequence[float]] | None = None,
    match_threshold: float = LEXICAL_MATCH_THRESHOLD,
    embedding_threshold: float = EMBEDDING_MATCH_THRESHOLD,
    ndcg_k: int = 10,
) -> None:
    """Recompute ``role_personalization_lift`` using contrasting roles from the same run group."""
    effective_emb_threshold = max(embedding_threshold, match_threshold)
    groups: dict[tuple[str, str, str], list[RunEvalMetrics]] = defaultdict(list)
    for res in results:
        groups[(res.meeting_id, res.variant, res.model_label)].append(res)

    for (meeting_id, variant, model_label), group_items in groups.items():
        if len(group_items) < 2:
            continue
        gold = gold_by_meeting.get(meeting_id, {})
        role_gold_map = gold.get("role_gold", {})
        for item in group_items:
            target_doc = docs_by_key.get((meeting_id, item.role_id, variant, model_label))
            if target_doc is None:
                continue
            other_docs = [
                docs_by_key[(meeting_id, other.role_id, variant, model_label)]
                for other in group_items
                if other.role_id != item.role_id
                and (meeting_id, other.role_id, variant, model_label) in docs_by_key
            ]
            if not other_docs:
                continue
            lift = compute_role_personalization_lift(
                target_doc,
                role_gold_map.get(item.role_id, {}),
                contrasting_docs=other_docs,
                k=ndcg_k,
                embeddings=embeddings,
                match_threshold=match_threshold,
                embedding_threshold=effective_emb_threshold,
            )
            item.role_personalization_lift = round(lift, 4)


_AGG_FIELDS = (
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
    "latency_sec",
    "llm_calls",
)

_OPTIONAL_AGG_FIELDS = frozenset(
    {
        "action_owner_accuracy",
        "action_deadline_accuracy",
        "risk_recall_eligible",
    }
)


def _aggregate_group(
    results: Sequence[RunEvalMetrics],
    key_fn: Callable[[RunEvalMetrics], str],
    key_name: str,
    order: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    buckets: dict[str, list[RunEvalMetrics]] = defaultdict(list)
    for r in results:
        buckets[key_fn(r)].append(r)

    keys = list(buckets.keys())
    if order:
        order_idx = {k: i for i, k in enumerate(order)}
        keys.sort(key=lambda k: (order_idx.get(k, len(order)), k))
    else:
        keys.sort()

    summary: list[dict[str, Any]] = []
    for k in keys:
        items = buckets[k]
        row: dict[str, Any] = {key_name: k, "runs": len(items)}
        for field_name in _AGG_FIELDS:
            vals = [
                float(val)
                for item in items
                if (val := getattr(item, field_name)) is not None
            ]
            if vals:
                row[field_name] = round(sum(vals) / len(vals), 4)
            elif field_name in _OPTIONAL_AGG_FIELDS:
                row[field_name] = None
            else:
                row[field_name] = 0.0
        summary.append(row)
    return summary


def aggregate_by_variant(
    results: Sequence[RunEvalMetrics],
    variant_order: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate evaluation metrics by pipeline/baseline variant."""
    return _aggregate_group(results, lambda r: r.variant, "variant", order=variant_order)


def aggregate_by_model(results: Sequence[RunEvalMetrics]) -> list[dict[str, Any]]:
    """Aggregate evaluation metrics by model profile / tag."""
    return _aggregate_group(results, lambda r: r.model_label, "model")


def aggregate_by_language(results: Sequence[RunEvalMetrics]) -> list[dict[str, Any]]:
    """Aggregate evaluation metrics by transcript language (``pl``, ``en``, ``mixed``)."""
    return _aggregate_group(results, lambda r: r.language, "language", order=("pl", "en", "mixed"))


def compute_ablation_deltas(
    variant_rows: Sequence[Mapping[str, Any]],
    baseline_variant: str = "baseline_single_prompt",
) -> list[dict[str, Any]]:
    """Compute metric deltas of every variant relative to *baseline_variant*."""
    base_row = next(
        (row for row in variant_rows if row.get("variant") == baseline_variant),
        None,
    )
    if base_row is None:
        return []

    delta_fields = (
        "decision_f1",
        "action_item_recall",
        "risk_recall",
        "risk_recall_eligible",
        "role_ndcg_at_k",
        "role_personalization_lift",
        "grounding_rate",
        "hallucination_rate",
        "latency_sec",
    )
    deltas: list[dict[str, Any]] = []
    for row in variant_rows:
        if row.get("variant") == baseline_variant:
            continue
        entry: dict[str, Any] = {"variant": row["variant"]}
        for f in delta_fields:
            row_val = row.get(f)
            base_val = base_row.get(f)
            if row_val is None or base_val is None:
                entry[f] = None
            else:
                entry[f] = round(float(row_val) - float(base_val), 4)
        deltas.append(entry)
    return deltas
