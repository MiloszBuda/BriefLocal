"""Stage 7: Structured synthesis of selected facts into a 6-section MinutesDocument."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from backend.app.llm.client import LLMClient
from backend.app.models.schemas import (
    ActionItem,
    BulletItem,
    DetectedLanguage,
    FactType,
    GlossaryTerm,
    GlossaryTermCreate,
    InclusionReason,
    MinutesDocument,
    OutputLanguageOption,
    ResolvedOutputLanguage,
    RoleProfile,
)

from .selector import SelectedFact, default_section_for_fact_type

_DETAIL_INSTRUCTIONS: dict[str, str] = {
    "low": (
        "Be very concise and executive-level "
        "(1 short sentence per bullet, high-level takeaways)."
    ),
    "medium": (
        "Use clear, balanced detail "
        "(1-2 concise sentences per bullet with concrete context)."
    ),
    "high": (
        "Preserve concrete technical, numerical, and operational details accurately per bullet."
    ),
}

_REASON_PRIORITY: dict[InclusionReason, int] = {
    "both": 3,
    "role_quota": 2,
    "global_quota": 1,
    "manual": 0,
}


class _SynthesizedBullet(BaseModel):
    fact_ids: list[str] = Field(default_factory=list)
    text: str = Field(min_length=1)
    fact_type: FactType = "discussion_point"
    topic_tags: list[str] = Field(default_factory=list)
    utterance_codes: list[str] = Field(default_factory=list)


class _SynthesizedActionItem(_SynthesizedBullet):
    fact_type: FactType = "action_item"
    owner: str | None = None
    task: str = ""
    deadline: str | None = None


class _SynthesizedMinutesPayload(BaseModel):
    executive_summary: str = Field(min_length=1)
    for_you: list[_SynthesizedBullet] = Field(default_factory=list)
    decisions: list[_SynthesizedBullet] = Field(default_factory=list)
    action_items: list[_SynthesizedActionItem] = Field(default_factory=list)
    risks_and_questions: list[_SynthesizedBullet] = Field(default_factory=list)
    other_topics: list[_SynthesizedBullet] = Field(default_factory=list)


def resolve_output_language(
    option: OutputLanguageOption,
    detected_language: DetectedLanguage,
) -> ResolvedOutputLanguage:
    """Resolve ``auto``/``pl``/``en`` into ``pl`` or ``en`` (mapping ``mixed`` -> ``pl``)."""
    if option == "en":
        return "en"
    if option == "pl":
        return "pl"
    return "en" if detected_language == "en" else "pl"


def _format_glossary(glossary: Sequence[GlossaryTerm | GlossaryTermCreate]) -> str:
    if not glossary:
        return "None."
    lines: list[str] = []
    for item in glossary:
        suffix = f" ({item.notes})" if item.notes else ""
        lines.append(f"- {item.term}: {item.expansion}{suffix}")
    return "\n".join(lines)


def _format_selected_facts(selected_facts: Sequence[SelectedFact]) -> str:
    lines: list[str] = []
    for sf in selected_facts:
        f = sf.fact
        codes = ", ".join(f.utterance_codes)
        tags = ", ".join(f.topic_tags) if f.topic_tags else "-"
        meta_parts = [
            f"id={f.id}",
            f"type={f.fact_type}",
            f"section={sf.section_hint}",
            f"for_you={str(sf.in_for_you).lower()}",
            f"reason={sf.inclusion_reason}",
            f"global={sf.global_importance:.2f}",
            f"role={sf.role_relevance:.2f}",
            f"codes=[{codes}]",
            f"tags=[{tags}]",
        ]
        if f.owner:
            meta_parts.append(f"owner={f.owner}")
        if f.deadline:
            meta_parts.append(f"deadline={f.deadline}")
        if f.scope == "role_deep_scan":
            meta_parts.append("deep_scan=true")
        lines.append(f"- ({' | '.join(meta_parts)}): {f.content}")
    return "\n".join(lines)


def _dedupe_codes(codes: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for code in codes:
        clean = code.strip().strip("[]").upper()
        if clean and clean not in seen:
            seen.add(clean)
            ordered.append(clean)
    return ordered


def _merge_tags(base_tags: Sequence[str], extra_tags: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for tag in [*base_tags, *extra_tags]:
        clean = tag.strip()
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            merged.append(clean)
    return merged


def _match_selected_facts(
    bullet: _SynthesizedBullet,
    facts_by_id: dict[str, SelectedFact],
    selected_facts: Sequence[SelectedFact],
) -> list[SelectedFact]:
    matched: list[SelectedFact] = []
    seen_ids: set[str] = set()
    for fid in bullet.fact_ids:
        sf = facts_by_id.get(fid.strip())
        if sf is not None and sf.fact.id not in seen_ids:
            seen_ids.add(sf.fact.id)
            matched.append(sf)
    if matched:
        return matched

    bullet_codes = set(_dedupe_codes(bullet.utterance_codes))
    if not bullet_codes:
        return []

    scored_matches: list[tuple[int, int, SelectedFact]] = []
    for sf in selected_facts:
        sf_codes = set(_dedupe_codes(sf.fact.utterance_codes))
        overlap = len(bullet_codes & sf_codes)
        if overlap > 0:
            type_match = int(sf.fact.fact_type == bullet.fact_type)
            scored_matches.append((overlap, type_match, sf))
    scored_matches.sort(key=lambda item: (-item[0], -item[1], item[2].fact.id))
    return [scored_matches[0][2]] if scored_matches else []


def _pick_inclusion_reason(matched: Sequence[SelectedFact]) -> InclusionReason:
    if not matched:
        return "global_quota"
    return max((sf.inclusion_reason for sf in matched), key=lambda r: _REASON_PRIORITY.get(r, 0))


def _build_bullet_from_synth(
    bullet: _SynthesizedBullet,
    bullet_id: str,
    matched: Sequence[SelectedFact],
) -> BulletItem:
    if matched:
        source_codes = _dedupe_codes(
            [code for sf in matched for code in sf.fact.utterance_codes]
        )
        llm_codes = _dedupe_codes(bullet.utterance_codes)
        # Keep LLM codes that exist in matched sources; fall back to full source codes.
        codes = [c for c in llm_codes if c in set(source_codes)] or source_codes
        global_imp = max(sf.global_importance for sf in matched)
        role_rel = max(sf.role_relevance for sf in matched)
        reason = _pick_inclusion_reason(matched)
        is_deep_scan = any(sf.fact.scope == "role_deep_scan" for sf in matched)
        tags = _merge_tags(
            [tag for sf in matched for tag in sf.fact.topic_tags],
            bullet.topic_tags,
        )
        fact_type = matched[0].fact.fact_type
    else:
        codes = _dedupe_codes(bullet.utterance_codes)
        global_imp = 0.0
        role_rel = 0.0
        reason = "global_quota"
        is_deep_scan = False
        tags = _merge_tags([], bullet.topic_tags)
        fact_type = bullet.fact_type

    return BulletItem(
        id=bullet_id,
        text=bullet.text.strip(),
        fact_type=fact_type,
        topic_tags=tags,
        utterance_codes=codes,
        global_importance=round(global_imp, 4),
        role_relevance=round(role_rel, 4),
        inclusion_reason=reason,
        is_deep_scan=is_deep_scan,
    )


def _build_action_from_synth(
    item: _SynthesizedActionItem,
    bullet_id: str,
    matched: Sequence[SelectedFact],
) -> ActionItem:
    base = _build_bullet_from_synth(item, bullet_id, matched)
    matched_owner = next((sf.fact.owner for sf in matched if sf.fact.owner), None)
    matched_deadline = next((sf.fact.deadline for sf in matched if sf.fact.deadline), None)
    owner = (item.owner or "").strip() or matched_owner
    deadline = (item.deadline or "").strip() or matched_deadline
    task = (item.task or "").strip() or base.text
    return ActionItem(
        id=base.id,
        text=base.text,
        fact_type="action_item",
        topic_tags=base.topic_tags,
        utterance_codes=base.utterance_codes,
        source_spans=base.source_spans,
        global_importance=base.global_importance,
        role_relevance=base.role_relevance,
        inclusion_reason=base.inclusion_reason,
        verification_status=base.verification_status,
        verification_note=base.verification_note,
        is_deep_scan=base.is_deep_scan,
        owner=owner,
        task=task,
        deadline=deadline,
    )


def _materialize_bullet(sf: SelectedFact, bullet_id: str) -> BulletItem:
    return BulletItem(
        id=bullet_id,
        text=sf.fact.content.strip(),
        fact_type=sf.fact.fact_type,
        topic_tags=list(sf.fact.topic_tags),
        utterance_codes=_dedupe_codes(sf.fact.utterance_codes),
        global_importance=round(sf.global_importance, 4),
        role_relevance=round(sf.role_relevance, 4),
        inclusion_reason=sf.inclusion_reason,
        is_deep_scan=sf.fact.scope == "role_deep_scan",
    )


def _materialize_action_item(sf: SelectedFact, bullet_id: str) -> ActionItem:
    text = sf.fact.content.strip()
    return ActionItem(
        id=bullet_id,
        text=text,
        fact_type="action_item",
        topic_tags=list(sf.fact.topic_tags),
        utterance_codes=_dedupe_codes(sf.fact.utterance_codes),
        global_importance=round(sf.global_importance, 4),
        role_relevance=round(sf.role_relevance, 4),
        inclusion_reason=sf.inclusion_reason,
        is_deep_scan=sf.fact.scope == "role_deep_scan",
        owner=sf.fact.owner,
        task=text,
        deadline=sf.fact.deadline,
    )


def _default_executive_summary(
    meeting_title: str,
    role: RoleProfile,
    selected_facts: Sequence[SelectedFact],
    lang: ResolvedOutputLanguage,
) -> str:
    if not selected_facts:
        if lang == "en":
            return f"No concrete facts were extracted for '{meeting_title}' ({role.name})."
        return f"Nie wyodrębniono konkretnych ustaleń ze spotkania „{meeting_title}” ({role.name})."

    dec_cnt = sum(1 for sf in selected_facts if sf.fact.fact_type == "decision")
    act_cnt = sum(1 for sf in selected_facts if sf.fact.fact_type == "action_item")
    risk_cnt = sum(1 for sf in selected_facts if sf.fact.fact_type in ("risk", "open_question"))
    if lang == "en":
        return (
            f"Summary of '{meeting_title}' personalized for {role.name}: "
            f"{dec_cnt} decision(s), {act_cnt} action item(s), and "
            f"{risk_cnt} risk(s)/open question(s)."
        )
    return (
        f"Podsumowanie spotkania „{meeting_title}” dla roli {role.name}: "
        f"{dec_cnt} decyzji, {act_cnt} zadań oraz {risk_cnt} ryzyk/pytań otwartych."
    )


def _reconcile_minutes_document(
    payload: _SynthesizedMinutesPayload,
    selected_facts: Sequence[SelectedFact],
    *,
    meeting_title: str,
    role: RoleProfile,
    output_language: ResolvedOutputLanguage,
) -> MinutesDocument:
    facts_by_id = {sf.fact.id: sf for sf in selected_facts}

    covered_for_you: set[str] = set()
    covered_decisions: set[str] = set()
    covered_actions: set[str] = set()
    covered_risks: set[str] = set()
    covered_other: set[str] = set()

    for_you: list[BulletItem] = []
    for idx, item in enumerate(payload.for_you, start=1):
        matched = _match_selected_facts(item, facts_by_id, selected_facts)
        covered_for_you.update(sf.fact.id for sf in matched)
        for_you.append(_build_bullet_from_synth(item, f"b-fy-{idx:02d}", matched))

    decisions: list[BulletItem] = []
    for idx, item in enumerate(payload.decisions, start=1):
        matched = _match_selected_facts(item, facts_by_id, selected_facts)
        covered_decisions.update(sf.fact.id for sf in matched)
        decisions.append(_build_bullet_from_synth(item, f"b-dec-{idx:02d}", matched))

    action_items: list[ActionItem] = []
    for idx, item in enumerate(payload.action_items, start=1):
        matched = _match_selected_facts(item, facts_by_id, selected_facts)
        covered_actions.update(sf.fact.id for sf in matched)
        action_items.append(_build_action_from_synth(item, f"b-act-{idx:02d}", matched))

    risks_and_questions: list[BulletItem] = []
    for idx, item in enumerate(payload.risks_and_questions, start=1):
        matched = _match_selected_facts(item, facts_by_id, selected_facts)
        covered_risks.update(sf.fact.id for sf in matched)
        risks_and_questions.append(_build_bullet_from_synth(item, f"b-rq-{idx:02d}", matched))

    other_topics: list[BulletItem] = []
    for idx, item in enumerate(payload.other_topics, start=1):
        matched = _match_selected_facts(item, facts_by_id, selected_facts)
        covered_other.update(sf.fact.id for sf in matched)
        other_topics.append(_build_bullet_from_synth(item, f"b-oth-{idx:02d}", matched))

    # Guarantee no selected fact is silently dropped by a small local LLM or default mock.
    for sf in selected_facts:
        fid = sf.fact.id
        if sf.in_for_you and fid not in covered_for_you:
            for_you.append(_materialize_bullet(sf, f"b-fy-{len(for_you) + 1:02d}"))
            covered_for_you.add(fid)

        target_global = default_section_for_fact_type(sf.fact.fact_type)
        if target_global == "decisions" and fid not in covered_decisions:
            decisions.append(_materialize_bullet(sf, f"b-dec-{len(decisions) + 1:02d}"))
            covered_decisions.add(fid)
        elif target_global == "action_items" and fid not in covered_actions:
            action_items.append(_materialize_action_item(sf, f"b-act-{len(action_items) + 1:02d}"))
            covered_actions.add(fid)
        elif target_global == "risks_and_questions" and fid not in covered_risks:
            risks_and_questions.append(
                _materialize_bullet(sf, f"b-rq-{len(risks_and_questions) + 1:02d}")
            )
            covered_risks.add(fid)
        elif (
            target_global == "other_topics"
            and not sf.in_for_you
            and fid not in covered_other
        ):
            other_topics.append(_materialize_bullet(sf, f"b-oth-{len(other_topics) + 1:02d}"))
            covered_other.add(fid)

    summary = payload.executive_summary.strip()
    if not summary:
        summary = _default_executive_summary(
            meeting_title, role, selected_facts, output_language
        )

    return MinutesDocument(
        meeting_title=meeting_title,
        role_name=role.name,
        output_language=output_language,
        executive_summary=summary,
        for_you=for_you,
        decisions=decisions,
        action_items=action_items,
        risks_and_questions=risks_and_questions,
        other_topics=other_topics,
    )


async def synthesize_minutes(
    selected_facts: list[SelectedFact],
    meeting_title: str,
    role: RoleProfile,
    output_language: OutputLanguageOption,
    detected_language: DetectedLanguage,
    glossary: Sequence[GlossaryTerm | GlossaryTermCreate],
    llm: LLMClient,
    *,
    model: str | None = None,
    num_ctx: int = 4096,
    think: bool | None = None,
) -> MinutesDocument:
    """Synthesize a structured 6-section MinutesDocument strictly from selected facts."""
    resolved_lang = resolve_output_language(output_language, detected_language)

    if not selected_facts:
        return MinutesDocument(
            meeting_title=meeting_title,
            role_name=role.name,
            output_language=resolved_lang,
            executive_summary=_default_executive_summary(
                meeting_title, role, selected_facts, resolved_lang
            ),
        )

    lang_label = "Polish (pl)" if resolved_lang == "pl" else "English (en)"
    detail_note = _DETAIL_INSTRUCTIONS.get(role.detail_level, _DETAIL_INSTRUCTIONS["medium"])

    system_prompt = (
        "You are an accurate meeting minutes synthesizer operating strictly offline.\n"
        f"Write ALL prose strictly in {lang_label}.\n"
        f"Detail style ({role.detail_level}): {detail_note}\n"
        "You MUST use ONLY the provided selected facts — never invent new decisions, owners, "
        "deadlines, metrics, or utterance codes.\n"
        "Populate the 6 fixed sections:\n"
        "1. `executive_summary`: 2-3 concise sentences capturing meeting context and outcomes.\n"
        "2. `for_you`: top highlights marked `for_you=true` tailored to the target role.\n"
        "3. `decisions`: all decision facts.\n"
        "4. `action_items`: all action_item facts with explicit `owner`, `task`, and `deadline` "
        "(leave null if not stated in the fact).\n"
        "5. `risks_and_questions`: all risk and open_question facts.\n"
        "6. `other_topics`: remaining discussion_point / metric facts not already placed in "
        "`for_you`.\n"
        "For EVERY bullet, copy the exact `fact_ids` and `utterance_codes` from the source fact(s)."
    )

    user_prompt = (
        f"Meeting title: {meeting_title}\n"
        f"Target role: {role.name}\n"
        f"Focus topics: {', '.join(role.focus_topics)}\n"
        f"Output language: {lang_label}\n\n"
        f"Domain glossary:\n{_format_glossary(glossary)}\n\n"
        f"Selected facts (sorted by priority):\n{_format_selected_facts(selected_facts)}"
    )

    payload = await llm.chat_json(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        _SynthesizedMinutesPayload,
        temperature=0.2,
        num_ctx=num_ctx,
        model=model,
        think=think,
    )

    return _reconcile_minutes_document(
        payload,
        selected_facts,
        meeting_title=meeting_title,
        role=role,
        output_language=resolved_lang,
    )
