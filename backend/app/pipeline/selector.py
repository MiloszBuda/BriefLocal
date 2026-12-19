"""Stage 6: Quota-based fact selection guaranteeing global coverage + role personalization."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from backend.app.models.schemas import ExtractedFact, FactType, InclusionReason, RoleProfile

from .scorer import ScoredFact

SectionHint = Literal[
    "for_you",
    "decisions",
    "action_items",
    "risks_and_questions",
    "other_topics",
]


class SelectedFact(BaseModel):
    """Fact chosen by quota selection with explicit provenance and target section hints."""

    fact: ExtractedFact
    global_importance: float = Field(ge=0.0, le=1.0)
    role_relevance: float = Field(ge=0.0, le=1.0)
    inclusion_reason: InclusionReason
    in_for_you: bool = False
    section_hint: SectionHint


def default_section_for_fact_type(fact_type: FactType) -> SectionHint:
    """Map a fact_type to its canonical global section."""
    if fact_type == "decision":
        return "decisions"
    if fact_type == "action_item":
        return "action_items"
    if fact_type in ("risk", "open_question"):
        return "risks_and_questions"
    return "other_topics"


def _compute_role_budget(max_bullets: int, override: int | None) -> int:
    if override is not None:
        return max(0, override)
    if max_bullets <= 1:
        return max(0, max_bullets)
    return max(2, min(5, round(max_bullets * 0.35)))


def select_facts_with_quotas(
    scored_facts: list[ScoredFact],
    role: RoleProfile,
    *,
    global_threshold: float = 0.72,
    role_threshold: float = 0.55,
    role_budget: int | None = None,
) -> list[SelectedFact]:
    """Select facts via 3-tier quota policy without ever dropping critical global items.

    1. Guaranteed global pool: ``fact_type in role.always_include`` AND
       ``global_importance >= global_threshold`` (``inclusion_reason="global_quota"``).
       Never truncated by ``role.max_bullets``.
    2. Role-personalized pool ("Dla Ciebie"): top facts with
       ``role_relevance >= role_threshold`` up to the role budget
       (``inclusion_reason="role_quota"``, or ``"both"`` if already in global pool).
    3. Supplemental general high-importance facts up to ``role.max_bullets``.
    """
    if not scored_facts:
        return []

    always_include = set(role.always_include)
    max_bullets = max(1, int(role.max_bullets))
    effective_role_budget = _compute_role_budget(max_bullets, role_budget)

    selected_by_id: dict[str, SelectedFact] = {}

    # Tier 1: Guaranteed global pool (never dropped even if exceeding max_bullets)
    global_candidates = [
        sf
        for sf in scored_facts
        if sf.fact.fact_type in always_include and sf.global_importance >= global_threshold
    ]
    global_candidates.sort(
        key=lambda sf: (-sf.global_importance, -sf.role_relevance, sf.fact.id)
    )
    for sf in global_candidates:
        selected_by_id[sf.fact.id] = SelectedFact(
            fact=sf.fact,
            global_importance=sf.global_importance,
            role_relevance=sf.role_relevance,
            inclusion_reason="global_quota",
            in_for_you=False,
            section_hint=default_section_for_fact_type(sf.fact.fact_type),
        )

    # Tier 2: Role-personalized pool ("Dla Ciebie")
    role_candidates = [sf for sf in scored_facts if sf.role_relevance >= role_threshold]
    role_candidates.sort(
        key=lambda sf: (-sf.role_relevance, -sf.global_importance, sf.fact.id)
    )
    for_you_count = 0
    for sf in role_candidates:
        if for_you_count >= effective_role_budget:
            break
        existing = selected_by_id.get(sf.fact.id)
        if existing is not None:
            existing.inclusion_reason = "both"
            existing.in_for_you = True
            for_you_count += 1
        elif len(selected_by_id) < max_bullets:
            # Avoid redundant bloat: discussion_point / metric role-only items belong in for_you
            section_hint = (
                "for_you"
                if sf.fact.fact_type in ("discussion_point", "metric")
                else default_section_for_fact_type(sf.fact.fact_type)
            )
            selected_by_id[sf.fact.id] = SelectedFact(
                fact=sf.fact,
                global_importance=sf.global_importance,
                role_relevance=sf.role_relevance,
                inclusion_reason="role_quota",
                in_for_you=True,
                section_hint=section_hint,
            )
            for_you_count += 1

    # Tier 3: Remaining general high-importance facts up to role.max_bullets
    if len(selected_by_id) < max_bullets:
        remaining = [sf for sf in scored_facts if sf.fact.id not in selected_by_id]
        remaining.sort(
            key=lambda sf: (
                sf.fact.fact_type not in always_include,
                -sf.global_importance,
                -sf.role_relevance,
                sf.fact.id,
            )
        )
        for sf in remaining:
            if len(selected_by_id) >= max_bullets:
                break
            selected_by_id[sf.fact.id] = SelectedFact(
                fact=sf.fact,
                global_importance=sf.global_importance,
                role_relevance=sf.role_relevance,
                inclusion_reason="global_quota",
                in_for_you=False,
                section_hint=default_section_for_fact_type(sf.fact.fact_type),
            )

    # Deterministic presentation order: role spotlight items first, then high global importance
    result = list(selected_by_id.values())
    result.sort(
        key=lambda item: (
            not item.in_for_you,
            -item.role_relevance if item.in_for_you else -item.global_importance,
            -item.global_importance,
            item.fact.id,
        )
    )
    return result
