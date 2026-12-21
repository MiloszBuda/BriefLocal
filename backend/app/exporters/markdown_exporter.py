"""Clean Markdown exporter for personalized meeting minutes."""

from __future__ import annotations

import re

from backend.app.models.schemas import BulletItem, MinutesDocument

_DIGITS_RE = re.compile(r"\d+")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _sanitize_inline_md(text: str) -> str:
    """Remove control chars and collapse embedded newlines for single-line Markdown items."""
    cleaned = _CTRL_CHARS_RE.sub("", text)
    return " ".join(cleaned.replace("\r\n", "\n").replace("\r", "\n").split("\n")).strip()


def _sanitize_block_md(text: str) -> str:
    """Remove control chars while preserving intentional paragraph newlines."""
    return _CTRL_CHARS_RE.sub("", text).strip()


def format_timestamp(seconds: float | None) -> str:
    """Format seconds as ``MM:SS`` or ``HH:MM:SS``."""
    if seconds is None or seconds < 0:
        return ""
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _fallback_index_label(utterance_code: str) -> str:
    """Convert an internal code like ``U008`` into a clean human index like ``#8``."""
    match = _DIGITS_RE.search(utterance_code)
    if match:
        return f"#{int(match.group(0))}"
    cleaned = utterance_code.strip().strip("[]")
    return f"#{cleaned}" if cleaned else "#"


def format_citations(item: BulletItem) -> str:
    """Render clean citation chips like ``[03:25]`` (or ``[#8]`` when no timestamp exists)."""
    if item.source_spans:
        chips: list[str] = []
        seen_codes: set[str] = set()
        seen_chips: set[str] = set()
        for span in item.source_spans:
            if span.utterance_code in seen_codes:
                continue
            seen_codes.add(span.utterance_code)
            ts = format_timestamp(span.start_sec)
            chip = f"[{ts}]" if ts else f"[{_fallback_index_label(span.utterance_code)}]"
            if chip not in seen_chips:
                seen_chips.add(chip)
                chips.append(chip)
        return " ".join(chips)

    if item.utterance_codes:
        chips = []
        seen_chips = set()
        for code in item.utterance_codes:
            chip = f"[{_fallback_index_label(code)}]"
            if chip not in seen_chips:
                seen_chips.add(chip)
                chips.append(chip)
        return " ".join(chips)

    return ""


def _verification_badge(item: BulletItem, *, is_en: bool) -> str:
    if item.verification_status == "partial":
        label = "Partial verification" if is_en else "Częściowo potwierdzone"
        badge = f"⚠️ [{label}]"
    elif item.verification_status == "unsupported":
        label = "Unsupported — needs review" if is_en else "Niepotwierdzone — wymaga sprawdzenia"
        badge = f"❗ [{label}]"
    else:
        return ""

    if item.verification_note:
        clean_note = _sanitize_inline_md(item.verification_note)
        if clean_note:
            return f"{badge} *({clean_note})*"
    return badge


def _escape_md_cell(text: str) -> str:
    return _sanitize_inline_md(text).replace("|", "\\|").strip()


def _format_bullet_line(item: BulletItem, *, include_citations: bool, is_en: bool) -> str:
    parts: list[str] = [_sanitize_inline_md(item.text)]
    if item.is_deep_scan:
        parts.append("`[Deep Scan]`")
    badge = _verification_badge(item, is_en=is_en)
    if badge:
        parts.append(badge)
    if include_citations:
        cites = format_citations(item)
        if cites:
            parts.append(cites)
    return f"- {' '.join(parts)}"


def export_markdown(doc: MinutesDocument, include_citations: bool = True) -> str:
    """Render a ``MinutesDocument`` into clean, readable Markdown."""
    is_en = doc.output_language == "en"
    safe_title = _sanitize_inline_md(doc.meeting_title)
    safe_role = _sanitize_inline_md(doc.role_name)
    lines: list[str] = []

    lines.append(f"# {safe_title}")
    lines.append("")
    if is_en:
        lines.append(f"**Role:** {safe_role}  ")
        lines.append(f"**Language:** {doc.output_language.upper()}")
    else:
        lines.append(f"**Rola:** {safe_role}  ")
        lines.append(f"**Język:** {doc.output_language.upper()}")
    lines.append("")

    # 1. Executive Summary
    lines.append("## Executive Summary" if is_en else "## Podsumowanie wykonawcze")
    lines.append("")
    lines.append(_sanitize_block_md(doc.executive_summary) if doc.executive_summary else "—")
    lines.append("")

    # 2. For You
    lines.append(f"## For You ({safe_role})" if is_en else f"## Dla Ciebie ({safe_role})")
    lines.append("")
    if doc.for_you:
        for item in doc.for_you:
            lines.append(
                _format_bullet_line(item, include_citations=include_citations, is_en=is_en)
            )
    else:
        lines.append(
            "_No role-specific highlights._" if is_en else "_Brak wyróżnionych punktów dla roli._"
        )
    lines.append("")

    # 3. Decisions
    lines.append("## Decisions" if is_en else "## Decyzje")
    lines.append("")
    if doc.decisions:
        for item in doc.decisions:
            lines.append(
                _format_bullet_line(item, include_citations=include_citations, is_en=is_en)
            )
    else:
        lines.append("_No formal decisions recorded._" if is_en else "_Brak formalnych decyzji._")
    lines.append("")

    # 4. Action Items
    lines.append("## Action Items" if is_en else "## Zadania (Action Items)")
    lines.append("")
    if doc.action_items:
        if include_citations:
            if is_en:
                lines.append("| Owner | Task | Deadline | Source |")
            else:
                lines.append("| Kto | Zadanie | Termin | Źródło |")
            lines.append("| --- | --- | --- | --- |")
        else:
            if is_en:
                lines.append("| Owner | Task | Deadline |")
            else:
                lines.append("| Kto | Zadanie | Termin |")
            lines.append("| --- | --- | --- |")

        for action in doc.action_items:
            owner = _escape_md_cell(action.owner or "—")
            task_body = (action.task or action.text or "—").strip()
            badge = _verification_badge(action, is_en=is_en)
            if action.is_deep_scan:
                task_body = f"{task_body} `[Deep Scan]`"
            if badge:
                task_body = f"{task_body} {badge}"
            task = _escape_md_cell(task_body)
            deadline = _escape_md_cell(action.deadline or "—")
            if include_citations:
                source = _escape_md_cell(format_citations(action) or "—")
                lines.append(f"| {owner} | {task} | {deadline} | {source} |")
            else:
                lines.append(f"| {owner} | {task} | {deadline} |")
    else:
        lines.append("_No action items._" if is_en else "_Brak przypisanych zadań._")
    lines.append("")

    # 5. Risks & Open Questions
    lines.append("## Risks & Open Questions" if is_en else "## Ryzyka i pytania otwarte")
    lines.append("")
    if doc.risks_and_questions:
        for item in doc.risks_and_questions:
            lines.append(
                _format_bullet_line(item, include_citations=include_citations, is_en=is_en)
            )
    else:
        lines.append(
            "_No risks or open questions identified._"
            if is_en
            else "_Brak zidentyfikowanych ryzyk i pytań otwartych._"
        )
    lines.append("")

    # 6. Other Topics
    lines.append("## Other Topics" if is_en else "## Pozostałe istotne tematy")
    lines.append("")
    if doc.other_topics:
        for item in doc.other_topics:
            lines.append(
                _format_bullet_line(item, include_citations=include_citations, is_en=is_en)
            )
    else:
        lines.append("_No additional topics._" if is_en else "_Brak dodatkowych tematów._")
    lines.append("")

    return "\n".join(lines)
