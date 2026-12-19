"""Stage 7: Structured synthesis of selected facts into a 6-section MinutesDocument."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from backend.app.llm.client import LLMClient, LLMValidationError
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

from .extractor import (
    _normalize_optional_str,
    extract_action_owner_and_deadline,
    require_all_properties_in_schema,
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

_PROMPT_ECHO_MARKERS: tuple[str, ...] = (
    "concise sentences",
    "meeting context and outcomes",
    "for_you=true",
    "tailored to the target role",
    "all decision facts",
    "action_item facts",
    "leave null if not stated",
    "risk and open_question facts",
    "remaining discussion_point",
    "not already placed in",
    "top highlights marked",
    "populate the 6 fixed sections",
    "use only the provided selected facts",
    "copy the exact fact_ids",
    "copy the exact `fact_ids`",
    "explicit `owner`, `task`, and `deadline`",
    "explicit owner, task, and deadline",
    "brief 2-3 sentence",
    "2-3 sentence prose overview",
    "null when absent",
    "strictly from selected facts",
)

_SCHEMA_BACKTICK_RE = re.compile(
    r"`(?:executive_summary|for_you|decisions|action_items|action_item|"
    r"risks_and_questions|other_topics|discussion_point|open_question|"
    r"fact_ids|utterance_codes|owner|task|deadline)`",
    flags=re.IGNORECASE,
)

_PL_DIACRITICS_RE = re.compile(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]")
_WORD_RE = re.compile(r"[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]+")

_PL_COMMON_WORDS = frozenset(
    {
        "i",
        "w",
        "na",
        "do",
        "z",
        "ze",
        "dla",
        "oraz",
        "jest",
        "nie",
        "się",
        "sie",
        "przez",
        "przed",
        "po",
        "od",
        "za",
        "przy",
        "pod",
        "nad",
        "jako",
        "czy",
        "ale",
        "lub",
        "też",
        "tez",
        "już",
        "juz",
        "tylko",
        "będzie",
        "bedzie",
        "mamy",
        "musi",
        "trzeba",
        "można",
        "mozna",
        "spotkania",
        "spotkanie",
        "decyzja",
        "ryzyko",
        "zadanie",
        "wdrożenie",
        "wdrozenie",
        "plan",
        "zespół",
        "zespol",
        "klient",
        "klienta",
        "brak",
        "ustalono",
        "zatwierdzono",
        "wyśle",
        "wysle",
        "przygotuje",
    }
)

_EN_BOILERPLATE_WORDS = frozenset(
    {
        "the",
        "and",
        "of",
        "to",
        "in",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "is",
        "will",
        "all",
        "not",
        "if",
        "by",
        "as",
        "or",
        "into",
        "about",
        "summary",
        "meeting",
        "facts",
        "decisions",
        "items",
        "highlights",
        "outcomes",
        "sentences",
        "capturing",
        "tailored",
        "remaining",
        "stated",
        "placed",
        "target",
        "role",
        "section",
        "sections",
        "provided",
        "bullets",
        "bullet",
    }
)

_require_all_properties = require_all_properties_in_schema


class _SynthesizedBullet(BaseModel):
    model_config = ConfigDict(json_schema_extra=_require_all_properties)

    fact_ids: list[str] = Field(default_factory=list)
    text: str = Field(min_length=1)
    fact_type: FactType = "discussion_point"
    topic_tags: list[str] = Field(default_factory=list)
    utterance_codes: list[str] = Field(default_factory=list)


class _SynthesizedActionItem(_SynthesizedBullet):
    model_config = ConfigDict(json_schema_extra=_require_all_properties)

    fact_type: FactType = "action_item"
    owner: str | None = None
    task: str = ""
    deadline: str | None = None


class _SynthesizedMinutesPayload(BaseModel):
    model_config = ConfigDict(json_schema_extra=_require_all_properties)

    executive_summary: str = Field(min_length=1)
    for_you: list[_SynthesizedBullet] = Field(default_factory=list)
    decisions: list[_SynthesizedBullet] = Field(default_factory=list)
    action_items: list[_SynthesizedActionItem] = Field(default_factory=list)
    risks_and_questions: list[_SynthesizedBullet] = Field(default_factory=list)
    other_topics: list[_SynthesizedBullet] = Field(default_factory=list)


def _is_prompt_echo_or_placeholder(
    text: str,
    output_language: ResolvedOutputLanguage,
) -> bool:
    """Detect instruction echoes, schema placeholders, or English boilerplate in PL mode."""
    cleaned = " ".join(text.split()).strip()
    if not cleaned or not any(ch.isalnum() for ch in cleaned):
        return True

    lowered = cleaned.lower()
    if any(marker in lowered for marker in _PROMPT_ECHO_MARKERS):
        return True

    if _SCHEMA_BACKTICK_RE.search(cleaned):
        return True

    if output_language == "pl":
        words = _WORD_RE.findall(lowered)
        if len(words) >= 5 and not _PL_DIACRITICS_RE.search(cleaned):
            pl_hits = sum(1 for w in words if w in _PL_COMMON_WORDS)
            en_hits = sum(1 for w in words if w in _EN_BOILERPLATE_WORDS)
            if pl_hits == 0 and en_hits >= 3:
                return True

    return False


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


def _infer_action_fields(
    owner: str | None,
    deadline: str | None,
    *,
    texts: Sequence[str],
    quotes: Sequence[str] = (),
) -> tuple[str | None, str | None]:
    resolved_owner = _normalize_optional_str(owner)
    resolved_deadline = _normalize_optional_str(deadline)
    if resolved_owner is not None and resolved_deadline is not None:
        return resolved_owner, resolved_deadline

    for text in texts:
        if not text:
            continue
        inferred_owner, inferred_deadline = extract_action_owner_and_deadline(text)
        resolved_owner = resolved_owner or inferred_owner
        resolved_deadline = resolved_deadline or inferred_deadline
        if resolved_owner is not None and resolved_deadline is not None:
            return resolved_owner, resolved_deadline

    for quote in quotes:
        if not quote:
            continue
        inferred_owner, inferred_deadline = extract_action_owner_and_deadline(quote)
        resolved_owner = resolved_owner or inferred_owner
        resolved_deadline = resolved_deadline or inferred_deadline
        if resolved_owner is not None and resolved_deadline is not None:
            return resolved_owner, resolved_deadline

    return resolved_owner, resolved_deadline


def _build_action_from_synth(
    item: _SynthesizedActionItem,
    bullet_id: str,
    matched: Sequence[SelectedFact],
    output_language: ResolvedOutputLanguage = "pl",
) -> ActionItem:
    base = _build_bullet_from_synth(item, bullet_id, matched)
    matched_owner = next(
        (
            _normalize_optional_str(sf.fact.owner)
            for sf in matched
            if _normalize_optional_str(sf.fact.owner)
        ),
        None,
    )
    matched_deadline = next(
        (
            _normalize_optional_str(sf.fact.deadline)
            for sf in matched
            if _normalize_optional_str(sf.fact.deadline)
        ),
        None,
    )
    raw_owner = _normalize_optional_str(item.owner) or matched_owner
    raw_deadline = _normalize_optional_str(item.deadline) or matched_deadline
    raw_task = (item.task or "").strip()
    if not raw_task or _is_prompt_echo_or_placeholder(raw_task, output_language):
        task = base.text
    else:
        task = raw_task

    owner, deadline = _infer_action_fields(
        raw_owner,
        raw_deadline,
        texts=[base.text, task, *(sf.fact.content for sf in matched)],
        quotes=[sf.fact.quote for sf in matched if sf.fact.quote],
    )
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
    owner, deadline = _infer_action_fields(
        sf.fact.owner,
        sf.fact.deadline,
        texts=[text],
        quotes=[sf.fact.quote] if sf.fact.quote else (),
    )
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
        owner=owner,
        task=text,
        deadline=deadline,
    )


def _clean_snippet(text: str, max_len: int = 140) -> str:
    collapsed = " ".join(text.split()).strip().rstrip(".")
    if len(collapsed) <= max_len:
        return collapsed
    cut = collapsed[: max_len - 1].rsplit(" ", 1)[0].rstrip(",;:")
    return (cut or collapsed[: max_len - 1]) + "…"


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

    decisions = sorted(
        (sf for sf in selected_facts if sf.fact.fact_type == "decision"),
        key=lambda sf: -sf.global_importance,
    )
    actions = sorted(
        (sf for sf in selected_facts if sf.fact.fact_type == "action_item"),
        key=lambda sf: -sf.global_importance,
    )
    risks = sorted(
        (sf for sf in selected_facts if sf.fact.fact_type in ("risk", "open_question")),
        key=lambda sf: -sf.global_importance,
    )
    fallback_top = sorted(
        selected_facts,
        key=lambda sf: -(sf.global_importance + sf.role_relevance),
    )

    sentences: list[str] = []
    if lang == "en":
        if decisions:
            lead = _clean_snippet(decisions[0].fact.content)
            sentences.append(
                f"During '{meeting_title}' ({role.name}), key decisions were agreed, "
                f"including: {lead}."
            )
        else:
            lead = _clean_snippet(fallback_top[0].fact.content)
            sentences.append(
                f"During '{meeting_title}' ({role.name}), the team aligned on key topics, "
                f"including: {lead}."
            )
        if actions:
            act_snippet = _clean_snippet(actions[0].fact.content)
            sentences.append(
                f"Next steps include {len(actions)} action item(s), notably: {act_snippet}."
            )
        if risks:
            risk_snippet = _clean_snippet(risks[0].fact.content)
            sentences.append(
                f"The team also flagged {len(risks)} risk(s)/open question(s), "
                f"such as: {risk_snippet}."
            )
        return " ".join(sentences)

    if decisions:
        lead = _clean_snippet(decisions[0].fact.content)
        sentences.append(
            f"Podczas spotkania „{meeting_title}” (perspektywa: {role.name}) podjęto kluczowe "
            f"decyzje ({len(decisions)}), w tym: {lead}."
        )
    else:
        lead = _clean_snippet(fallback_top[0].fact.content)
        sentences.append(
            f"Spotkanie „{meeting_title}” (perspektywa: {role.name}) dotyczyło kluczowych "
            f"ustaleń, w tym: {lead}."
        )
    if actions:
        act_snippet = _clean_snippet(actions[0].fact.content)
        sentences.append(
            f"Wyznaczono zadania operacyjne ({len(actions)}), w szczególności: {act_snippet}."
        )
    if risks:
        risk_snippet = _clean_snippet(risks[0].fact.content)
        sentences.append(
            f"Zidentyfikowano również ryzyka i kwestie otwarte ({len(risks)}), "
            f"m.in.: {risk_snippet}."
        )
    return " ".join(sentences)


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
    for item in payload.for_you:
        if _is_prompt_echo_or_placeholder(item.text, output_language):
            continue
        matched = _match_selected_facts(item, facts_by_id, selected_facts)
        if not matched:
            continue
        covered_for_you.update(sf.fact.id for sf in matched)
        for_you.append(_build_bullet_from_synth(item, f"b-fy-{len(for_you) + 1:02d}", matched))

    decisions: list[BulletItem] = []
    for item in payload.decisions:
        if _is_prompt_echo_or_placeholder(item.text, output_language):
            continue
        matched = _match_selected_facts(item, facts_by_id, selected_facts)
        if not matched:
            continue
        covered_decisions.update(sf.fact.id for sf in matched)
        decisions.append(
            _build_bullet_from_synth(item, f"b-dec-{len(decisions) + 1:02d}", matched)
        )

    action_items: list[ActionItem] = []
    for item in payload.action_items:
        if _is_prompt_echo_or_placeholder(item.text, output_language):
            continue
        matched = _match_selected_facts(item, facts_by_id, selected_facts)
        if not matched:
            continue
        covered_actions.update(sf.fact.id for sf in matched)
        action_items.append(
            _build_action_from_synth(
                item,
                f"b-act-{len(action_items) + 1:02d}",
                matched,
                output_language=output_language,
            )
        )

    risks_and_questions: list[BulletItem] = []
    for item in payload.risks_and_questions:
        if _is_prompt_echo_or_placeholder(item.text, output_language):
            continue
        matched = _match_selected_facts(item, facts_by_id, selected_facts)
        if not matched:
            continue
        covered_risks.update(sf.fact.id for sf in matched)
        risks_and_questions.append(
            _build_bullet_from_synth(item, f"b-rq-{len(risks_and_questions) + 1:02d}", matched)
        )

    other_topics: list[BulletItem] = []
    for item in payload.other_topics:
        if _is_prompt_echo_or_placeholder(item.text, output_language):
            continue
        matched = _match_selected_facts(item, facts_by_id, selected_facts)
        if not matched:
            continue
        covered_other.update(sf.fact.id for sf in matched)
        other_topics.append(
            _build_bullet_from_synth(item, f"b-oth-{len(other_topics) + 1:02d}", matched)
        )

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
    if not summary or _is_prompt_echo_or_placeholder(summary, output_language):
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
        "You synthesize structured meeting minutes strictly offline from verified facts.\n"
        f"Write every text field (executive_summary, bullet texts, and task descriptions) "
        f"strictly in {lang_label}. Do NOT output English meta-text or field descriptions when "
        "writing Polish, and NEVER copy prompt instructions or placeholder wording into any "
        "JSON field.\n"
        f"Apply this detail style ({role.detail_level}): {detail_note}\n"
        "Use ONLY the facts listed in the user message — never invent decisions, owners, "
        "deadlines, metrics, or utterance codes. If a source fact is a terse fragment such as a "
        "bare date or bare metric, phrase the bullet as a complete, self-contained sentence "
        "grounded strictly in the provided facts.\n"
        "In executive_summary, write two or three natural sentences summarizing the real meeting "
        "topic, main decisions, next steps, and key risks.\n"
        "Route facts into sections cleanly: put highlights flagged for_you=true into for_you "
        "tailored for the target role; put decision facts into decisions; put action_item facts "
        "into action_items with explicit owner, task, and deadline (use null only when absent "
        "from the fact); put risk and open_question facts into risks_and_questions; and put any "
        "remaining discussion_point or metric facts not already in for_you into other_topics.\n"
        "Every bullet and action item MUST include non-empty fact_ids and exact utterance_codes "
        "copied verbatim from the source facts. Keep every bullet `text` to ONE concise sentence "
        "(under 22 words), keep each action item `task` short (5-12 words without repeating owner "
        "or deadline), and keep `topic_tags` to at most 1-2 short tags so the JSON stays compact. "
        "Leave a section list empty if no facts belong to it."
    )

    user_prompt = (
        f"Meeting title: {meeting_title}\n"
        f"Target role: {role.name}\n"
        f"Focus topics: {', '.join(role.focus_topics)}\n"
        f"Output language: {lang_label}\n\n"
        f"Domain glossary:\n{_format_glossary(glossary)}\n\n"
        f"Selected facts (sorted by priority):\n{_format_selected_facts(selected_facts)}"
    )

    try:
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
    except LLMValidationError:
        payload = _SynthesizedMinutesPayload(
            executive_summary=_default_executive_summary(
                meeting_title, role, selected_facts, resolved_lang
            )
        )

    return _reconcile_minutes_document(
        payload,
        selected_facts,
        meeting_title=meeting_title,
        role=role,
        output_language=resolved_lang,
    )
