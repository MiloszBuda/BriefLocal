"""Stage 6: Quota-based fact selection guaranteeing global coverage + role personalization."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from backend.app.models.schemas import ExtractedFact, FactType, InclusionReason, RoleProfile

from .scorer import ScoredFact, _lexical_similarity

SectionHint = Literal[
    "for_you",
    "decisions",
    "action_items",
    "risks_and_questions",
    "other_topics",
]

_ROLE_FALLBACK_THRESHOLD = 0.42
_OTHER_TOPICS_MIN_GLOBAL_IMPORTANCE = 0.55
_PREFERRED_FOR_YOU_TYPES: frozenset[FactType] = frozenset(
    {"metric", "discussion_point", "decision"}
)

_TECH_DEPRIO_ROLE_TRIGGERS: tuple[str, ...] = (
    "szczegóły tech",
    "szczegoly tech",
    "szczegóły implement",
    "szczegoly implement",
    "implementac",
    "niskopoziom",
    "dług tech",
    "dlug tech",
    "refactor",
    "refaktor",
    "ci/cd",
)

_LOW_LEVEL_TECH_STRONG_RE = re.compile(
    r"(?:/v\d+/|(?<!\w)endpoint\w*|(?<!\w)integer\b|(?<!\w)varchar\b|schemat\w*\s+baz|"
    r"kolumn\w*\s+[`'\"]?\w+|(?<!\w)ci/cd\b|(?<!\w)gitlab\b|(?<!\w)rabbitmq\b|"
    r"idempotenc\w*|story\s+point\w*|dan\w*\s+testow\w*|merge\s+request\w*|"
    r"refaktor\w*|refactor\w*|dług\w*\s+techniczn\w*|dlug\w*\s+techniczn\w*|"
    r"test\w*\s+regresj\w*|estymacj\w*\s+regresj\w*|środowisk\w*\s+staging\w*|"
    r"srodowisk\w*\s+staging\w*)",
    flags=re.IGNORECASE,
)

_LOW_LEVEL_TECH_SOFT_RE = re.compile(
    r"(?:\bsql\b|\bstaging\w*\b|\bregresj\w*\b|\bwebhook\w*\b|\bmikroserwis\w*\b|"
    r"\bapi\b|\bmigracj\w*\b|\bkolumn\w*\b|\bpgbouncer\b|\bkubernetes\b)",
    flags=re.IGNORECASE,
)

_BUSINESS_RISK_SIGNAL_RE = re.compile(
    r"(?:\bsla\b|kontrakt\w*|kar\w*\s+umown\w*|przetarg\w*|konkurenc\w*|budżet\w*|budzet\w*|"
    r"\broi\b|przychod\w*|\bmrr\b|\barr\b|\bchurn\b|\bebitda\b|compliance|\brodo\b|\bgdpr\b|"
    r"\baudyt\w*\b|\biso\s*\d+|podat\w*\s+vat|\bvat\b|prawn\w*|utrat\w*\s+klient|"
    r"eskalacj\w*\s+do\s+ceo|\bcfo\b|\bceo\b|zarząd\w*|zarzad\w*|upsell\w*)",
    flags=re.IGNORECASE,
)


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


def _compute_dedicated_role_slots(
    max_bullets: int,
    effective_role_budget: int,
) -> int:
    """Dedicated non-Tier-1 slots so Tier 1 never starves role-specific metrics/topics."""
    if effective_role_budget <= 0:
        return 0
    return min(effective_role_budget, min(4, max(2, max_bullets // 3)))


def _compute_other_topics_reserve(max_bullets: int) -> int:
    """Reserved slots for high-signal ``metric``/``discussion_point`` facts in ``other_topics``."""
    if max_bullets >= 10:
        return 3
    if max_bullets >= 6:
        return 2
    return 0


def _fact_match_text(sf: ScoredFact) -> str:
    parts = [sf.fact.content]
    if sf.fact.topic_tags:
        parts.append(" ".join(sf.fact.topic_tags))
    return " ".join(parts)


def _max_topic_lexical(sf: ScoredFact, topics: list[str]) -> float:
    if not topics:
        return 0.0
    text = _fact_match_text(sf)
    return max((_lexical_similarity(text, topic) for topic in topics if topic.strip()), default=0.0)


def _role_deprioritizes_tech(role: RoleProfile) -> bool:
    return any(
        any(trig in dep.lower() for trig in _TECH_DEPRIO_ROLE_TRIGGERS)
        for dep in role.deprioritize
    )


def _has_low_level_tech_signal(text: str) -> bool:
    if _LOW_LEVEL_TECH_STRONG_RE.search(text):
        return True
    soft_hits = {m.group(0).lower()[:5] for m in _LOW_LEVEL_TECH_SOFT_RE.finditer(text)}
    return len(soft_hits) >= 2


def _has_business_risk_signal(text: str) -> bool:
    return bool(_BUSINESS_RISK_SIGNAL_RE.search(text))


def _is_deprioritized_fact(sf: ScoredFact, role: RoleProfile) -> bool:
    """Return True when a fact clearly matches ``role.deprioritize`` over ``role.focus_topics``."""
    if not role.deprioritize:
        return False

    is_business_role = role.detail_level == "low" or "risk" not in set(role.always_include)
    text = _fact_match_text(sf)
    has_biz_signal = _has_business_risk_signal(text)

    if sf.max_deprioritize_sim >= 0.50 and sf.max_deprioritize_sim > sf.max_focus_sim + 0.03:
        keep_biz = (
            is_business_role
            and has_biz_signal
            and sf.max_deprioritize_sim <= sf.max_focus_sim + 0.12
        )
        if not keep_biz:
            return True

    if is_business_role and _role_deprioritizes_tech(role):
        # Slightly tighter embedding guard when deprioritize clearly exceeds focus for
        # Executive (detail_level="low") or Sales (risk not in always_include).
        if (
            sf.max_deprioritize_sim >= 0.46
            and sf.max_deprioritize_sim > sf.max_focus_sim + 0.02
            and not has_biz_signal
        ):
            return True
        # Keep low-level engineering/implementation facts (endpoints, DB column types,
        # staging test data, regression estimates, internal refactoring) out of
        # Executive/Sales highlights & risks while preserving genuine business risks.
        if (
            _has_low_level_tech_signal(text)
            and not has_biz_signal
            and sf.max_focus_sim <= sf.max_deprioritize_sim + 0.05
            and _max_topic_lexical(sf, role.focus_topics) < 0.45
        ):
            return True

    lex_deprio = _max_topic_lexical(sf, role.deprioritize)
    if lex_deprio < 0.55:
        return False
    lex_focus = _max_topic_lexical(sf, role.focus_topics)
    return lex_deprio > lex_focus


def _for_you_rank_key(
    sf: ScoredFact,
    role: RoleProfile,
) -> tuple[float, int, int, float, float, str]:
    """Sort key for ``for_you`` highlights: strictly by ``role_relevance`` descending.

    Tie-breakers penalize facts matching ``role.deprioritize`` and prefer
    ``metric``/``discussion_point``/``decision`` facts that genuinely match
    ``role.focus_topics`` over generic operational risks.
    """
    deprio_flag = 1 if _is_deprioritized_fact(sf, role) else 0
    lex_focus = _max_topic_lexical(sf, role.focus_topics)
    strong_focus_match = (
        sf.fact.fact_type in _PREFERRED_FOR_YOU_TYPES
        and (lex_focus >= 0.25 or sf.max_focus_sim >= 0.45 or not role.focus_topics)
    )
    preferred_flag = 0 if strong_focus_match else 1
    net_focus_margin = round(sf.max_focus_sim - sf.max_deprioritize_sim, 4)
    return (
        -round(sf.role_relevance, 4),
        deprio_flag,
        preferred_flag,
        -net_focus_margin,
        -round(sf.global_importance, 4),
        sf.fact.id,
    )


def select_facts_with_quotas(
    scored_facts: list[ScoredFact],
    role: RoleProfile,
    *,
    global_threshold: float = 0.72,
    role_threshold: float = 0.55,
    role_budget: int | None = None,
) -> list[SelectedFact]:
    """Select facts via 3-tier quota policy with dedicated role & other-topic reserves.

    1. Guaranteed global pool: ``fact_type in role.always_include`` AND
       ``global_importance >= global_threshold`` (``inclusion_reason="global_quota"``).
       Never truncated by ``role.max_bullets``.
    2. Dedicated Role-Specific Quota + ``for_you`` ("Dla Ciebie") highlights:
       always reserves ``min(4, max(2, max_bullets // 3))`` slots for top non-Tier-1
       facts exceeding ``role_threshold`` (or ``>= 0.42`` fallback if none exceed
       ``role_threshold``) so Tier 1 can never starve role-specific metrics and
       discussion points. ``for_you`` highlights (up to ``effective_role_budget``)
       are sorted strictly by ``role_relevance`` descending with deprioritize guards.
    3. Dedicated ``other_topics`` reserve (2-3 high-importance ``metric`` /
       ``discussion_point`` facts with ``global_importance >= 0.55`` not in ``for_you``)
       plus supplemental fill up to ``role.max_bullets``.
    """
    if not scored_facts:
        return []

    always_include = set(role.always_include)
    max_bullets = max(1, int(role.max_bullets))
    effective_role_budget = _compute_role_budget(max_bullets, role_budget)
    dedicated_role_slots = _compute_dedicated_role_slots(max_bullets, effective_role_budget)
    other_topics_reserve = _compute_other_topics_reserve(max_bullets)

    scored_by_id: dict[str, ScoredFact] = {sf.fact.id: sf for sf in scored_facts}
    selected_by_id: dict[str, SelectedFact] = {}

    # Tier 1: Guaranteed global pool capped proportionally for long (e.g. 2-hour) meetings.
    # For executive-level (detail_level="low") roles, exclude strongly deprioritized
    # micro-ops risks while keeping every global decision untouched.
    tier1_cap = max(max_bullets * 2, 24)
    global_candidates = [
        sf
        for sf in scored_facts
        if sf.fact.fact_type in always_include
        and sf.global_importance >= global_threshold
        and not (
            role.detail_level == "low"
            and sf.fact.fact_type == "risk"
            and _is_deprioritized_fact(sf, role)
        )
    ]
    global_candidates.sort(
        key=lambda sf: (-sf.global_importance, -sf.role_relevance, sf.fact.id)
    )
    for sf in global_candidates[:tier1_cap]:
        selected_by_id[sf.fact.id] = SelectedFact(
            fact=sf.fact,
            global_importance=sf.global_importance,
            role_relevance=sf.role_relevance,
            inclusion_reason="global_quota",
            in_for_you=False,
            section_hint=default_section_for_fact_type(sf.fact.fact_type),
        )
    tier1_ids = set(selected_by_id.keys())

    # Tier 2A: Dedicated Role-Specific Quota for non-Tier-1 facts (never starved by Tier 1)
    dedicated_role_facts: list[ScoredFact] = []
    if dedicated_role_slots > 0:
        non_tier1 = [sf for sf in scored_facts if sf.fact.id not in tier1_ids]
        qualified_non_tier1 = [
            sf
            for sf in non_tier1
            if sf.role_relevance >= role_threshold and not _is_deprioritized_fact(sf, role)
        ]
        if not qualified_non_tier1:
            fallback_floor = min(role_threshold, _ROLE_FALLBACK_THRESHOLD)
            qualified_non_tier1 = [
                sf
                for sf in non_tier1
                if sf.role_relevance >= fallback_floor and not _is_deprioritized_fact(sf, role)
            ]
        qualified_non_tier1.sort(key=lambda sf: _for_you_rank_key(sf, role))
        dedicated_role_facts = qualified_non_tier1[:dedicated_role_slots]
        for sf in dedicated_role_facts:
            selected_by_id[sf.fact.id] = SelectedFact(
                fact=sf.fact,
                global_importance=sf.global_importance,
                role_relevance=sf.role_relevance,
                inclusion_reason="role_quota",
                in_for_you=False,
                section_hint=default_section_for_fact_type(sf.fact.fact_type),
            )

    # Tier 2B: Choose top `for_you` ("Dla Ciebie") highlights up to effective_role_budget
    if effective_role_budget > 0:
        tier1_for_you_candidates = [
            scored_by_id[fid]
            for fid in tier1_ids
            if scored_by_id[fid].role_relevance >= role_threshold
            and not _is_deprioritized_fact(scored_by_id[fid], role)
        ]
        if not tier1_for_you_candidates:
            fallback_floor = min(role_threshold, _ROLE_FALLBACK_THRESHOLD)
            tier1_for_you_candidates = [
                scored_by_id[fid]
                for fid in tier1_ids
                if scored_by_id[fid].role_relevance >= fallback_floor
                and not _is_deprioritized_fact(scored_by_id[fid], role)
            ]
        tier1_for_you_candidates.sort(key=lambda sf: _for_you_rank_key(sf, role))

        # Reserve up to half of `for_you` slots (at least 1 when available) for dedicated
        # role-specific non-Tier-1 facts so generic Tier-1 items cannot crowd them out.
        guaranteed_role_for_you = min(
            len(dedicated_role_facts),
            max(1, effective_role_budget // 2),
        )
        chosen_for_you: list[ScoredFact] = list(dedicated_role_facts[:guaranteed_role_for_you])
        chosen_ids = {sf.fact.id for sf in chosen_for_you}

        remaining_for_you_pool = [
            sf
            for sf in [*dedicated_role_facts[guaranteed_role_for_you:], *tier1_for_you_candidates]
            if sf.fact.id not in chosen_ids
        ]
        remaining_for_you_pool.sort(key=lambda sf: _for_you_rank_key(sf, role))
        slots_left = max(0, effective_role_budget - len(chosen_for_you))
        chosen_for_you.extend(remaining_for_you_pool[:slots_left])

        # Also pull any additional non-Tier-1 role candidates if budget & max_bullets still allow
        if len(chosen_for_you) < effective_role_budget and len(selected_by_id) < max_bullets:
            extra_role_pool = [
                sf
                for sf in scored_facts
                if sf.fact.id not in selected_by_id
                and sf.role_relevance >= role_threshold
                and not _is_deprioritized_fact(sf, role)
            ]
            extra_role_pool.sort(key=lambda sf: _for_you_rank_key(sf, role))
            for sf in extra_role_pool:
                if (
                    len(chosen_for_you) >= effective_role_budget
                    or len(selected_by_id) >= max_bullets
                ):
                    break
                selected_by_id[sf.fact.id] = SelectedFact(
                    fact=sf.fact,
                    global_importance=sf.global_importance,
                    role_relevance=sf.role_relevance,
                    inclusion_reason="role_quota",
                    in_for_you=False,
                    section_hint=default_section_for_fact_type(sf.fact.fact_type),
                )
                chosen_for_you.append(sf)

        for sf in chosen_for_you:
            item = selected_by_id[sf.fact.id]
            item.in_for_you = True
            if sf.fact.id in tier1_ids:
                item.inclusion_reason = "both"
            else:
                item.inclusion_reason = "role_quota"
                if sf.fact.fact_type in ("discussion_point", "metric"):
                    item.section_hint = "for_you"

    # Tier 2C: For roles that don't always_include risks (e.g. Sales), surface up to 2
    # client/role-relevant risks so `Ryzyka i pytania otwarte` isn't artificially empty.
    if "risk" not in always_include and max_bullets >= 6:
        has_risk = any(
            item.fact.fact_type == "risk" for item in selected_by_id.values()
        )
        if not has_risk:
            role_risks = [
                sf
                for sf in scored_facts
                if sf.fact.id not in selected_by_id
                and sf.fact.fact_type == "risk"
                and sf.global_importance >= global_threshold
                and sf.role_relevance >= 0.45
                and not _is_deprioritized_fact(sf, role)
            ]
            role_risks.sort(key=lambda sf: _for_you_rank_key(sf, role))
            for sf in role_risks[:2]:
                selected_by_id[sf.fact.id] = SelectedFact(
                    fact=sf.fact,
                    global_importance=sf.global_importance,
                    role_relevance=sf.role_relevance,
                    inclusion_reason="role_quota",
                    in_for_you=False,
                    section_hint="risks_and_questions",
                )

    # Tier 3A: Reserved `other_topics` slots so rich meetings always populate "Pozostałe tematy"
    if other_topics_reserve > 0:
        existing_other_count = sum(
            1
            for item in selected_by_id.values()
            if default_section_for_fact_type(item.fact.fact_type) == "other_topics"
            and not item.in_for_you
        )
        needed_other = max(0, other_topics_reserve - existing_other_count)
        if needed_other > 0:
            other_candidates = [
                sf
                for sf in scored_facts
                if sf.fact.id not in selected_by_id
                and sf.fact.fact_type in ("metric", "discussion_point")
                and sf.global_importance >= _OTHER_TOPICS_MIN_GLOBAL_IMPORTANCE
            ]
            other_candidates.sort(
                key=lambda sf: (
                    _is_deprioritized_fact(sf, role),
                    -sf.global_importance,
                    -sf.role_relevance,
                    sf.fact.id,
                )
            )
            for sf in other_candidates[:needed_other]:
                selected_by_id[sf.fact.id] = SelectedFact(
                    fact=sf.fact,
                    global_importance=sf.global_importance,
                    role_relevance=sf.role_relevance,
                    inclusion_reason="global_quota",
                    in_for_you=False,
                    section_hint="other_topics",
                )

    # Tier 3B: Remaining general high-importance facts up to role.max_bullets
    if len(selected_by_id) < max_bullets:
        remaining = [
            sf
            for sf in scored_facts
            if sf.fact.id not in selected_by_id
            and not (sf.fact.fact_type not in always_include and _is_deprioritized_fact(sf, role))
            and not (
                role.detail_level == "low"
                and sf.fact.fact_type == "risk"
                and _is_deprioritized_fact(sf, role)
            )
        ]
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

    # Deterministic presentation order: `for_you` strictly sorted by role_relevance desc
    # (with focus/deprioritize tie-breaker), followed by remaining items by global importance.
    for_you_items = [item for item in selected_by_id.values() if item.in_for_you]
    other_items = [item for item in selected_by_id.values() if not item.in_for_you]
    for_you_items.sort(key=lambda item: _for_you_rank_key(scored_by_id[item.fact.id], role))
    other_items.sort(
        key=lambda item: (-item.global_importance, -item.role_relevance, item.fact.id)
    )
    return [*for_you_items, *other_items]
