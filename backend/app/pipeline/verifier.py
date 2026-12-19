"""Stage 8: Two-stage grounding and anti-hallucination verification."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.llm.client import LLMClient
from backend.app.models.schemas import (
    ActionItem,
    BulletItem,
    MinutesDocument,
    PipelineConfig,
    SourceSpan,
    Utterance,
    VerificationStatus,
)

_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*%?\b")
_WORD_RE = re.compile(r"[a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]+")
_CODE_CLEAN_RE = re.compile(r"U\d{3,4}", flags=re.IGNORECASE)

_GENERIC_OWNERS = frozenset(
    {
        "tbd",
        "tba",
        "team",
        "all",
        "everyone",
        "zespół",
        "zespol",
        "wszyscy",
        "nieznany",
        "unknown",
        "n/a",
        "brak",
    }
)

_STATUS_SEVERITY: dict[VerificationStatus, int] = {
    "supported": 0,
    "unverified": 1,
    "partial": 2,
    "unsupported": 3,
}

_VERIFY_BATCH_SIZE = 12


class _BulletJudgment(BaseModel):
    bullet_id: str
    status: Literal["supported", "partial", "unsupported"]
    note: str = ""


class _BatchVerificationResult(BaseModel):
    judgments: list[_BulletJudgment] = Field(default_factory=list)


def _normalize_code(raw: str) -> str:
    match = _CODE_CLEAN_RE.search(str(raw))
    return match.group(0).upper() if match else str(raw).strip().strip("[]").upper()


def _extract_quote(utterance_text: str, max_len: int = 180) -> str:
    cleaned = " ".join(utterance_text.split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def _extract_numeric_tokens(text: str) -> list[str]:
    seen: set[str] = set()
    tokens: list[str] = []
    for tok in _NUMBER_TOKEN_RE.findall(text):
        normalized = tok.replace(",", ".")
        if normalized not in seen:
            seen.add(normalized)
            tokens.append(tok)
    return tokens


def _number_appears_in_source(token: str, source_text: str) -> bool:
    source_norm = source_text.lower()
    tok_lower = token.lower()
    if tok_lower in source_norm:
        return True
    # Compare digits-only / comma-vs-dot variants (e.g. "20,5" vs "20.5", "50 000" vs "50000")
    alt_dot = tok_lower.replace(",", ".")
    alt_comma = tok_lower.replace(".", ",")
    if alt_dot in source_norm or alt_comma in source_norm:
        return True
    compact_source = re.sub(r"[\s_]+", "", source_norm)
    compact_tok = re.sub(r"[\s_]+", "", tok_lower)
    return compact_tok in compact_source


def _owner_appears_in_sources(owner: str, cited_utts: Sequence[Utterance]) -> bool:
    cleaned = owner.strip().lower()
    if not cleaned or cleaned in _GENERIC_OWNERS:
        return True

    combined = " ".join(f"{u.speaker} {u.text}" for u in cited_utts).lower()
    if cleaned in combined:
        return True

    owner_tokens = [tok for tok in _WORD_RE.findall(cleaned) if len(tok) >= 2]
    source_tokens = set(_WORD_RE.findall(combined))
    for tok in owner_tokens:
        if tok in source_tokens:
            return True
        # Handle Polish inflections (e.g. Anna/Anny/Annie, Marek/Marka, Kasia/Kasi)
        if len(tok) >= 4:
            stem = tok[:4]
            if any(src.startswith(stem) for src in source_tokens if len(src) >= 4):
                return True
    return False


def _verify_single_bullet_stage1(
    bullet: BulletItem,
    utt_map: dict[str, Utterance],
) -> tuple[BulletItem, int]:
    """Deterministic Stage 1 grounding and entity/number/date verification for one bullet."""
    valid_codes: list[str] = []
    invalid_codes: list[str] = []
    seen_valid: set[str] = set()

    for raw in bullet.utterance_codes:
        code = _normalize_code(raw)
        if not code:
            continue
        if code in utt_map:
            if code not in seen_valid:
                seen_valid.add(code)
                valid_codes.append(code)
        else:
            invalid_codes.append(code)

    spans: list[SourceSpan] = []
    cited_utts: list[Utterance] = []
    for code in valid_codes:
        utt = utt_map[code]
        cited_utts.append(utt)
        spans.append(
            SourceSpan(
                utterance_code=utt.utterance_code,
                speaker=utt.speaker,
                start_sec=utt.start_sec,
                end_sec=utt.end_sec,
                start_char=utt.start_char,
                end_char=utt.end_char,
                quote=_extract_quote(utt.text),
            )
        )

    if not valid_codes:
        note = (
            f"Invalid utterance citations: {', '.join(invalid_codes)}."
            if invalid_codes
            else "Missing utterance citations."
        )
        updated = bullet.model_copy(
            update={
                "utterance_codes": [],
                "source_spans": [],
                "verification_status": "unsupported",
                "verification_note": note,
            }
        )
        return updated, len(invalid_codes)

    issues: list[str] = []
    if invalid_codes:
        issues.append(f"Removed invalid citations: {', '.join(invalid_codes)}")

    source_text = " ".join(f"{u.speaker}: {u.text}" for u in cited_utts)
    check_text = bullet.text
    if isinstance(bullet, ActionItem) and bullet.deadline:
        check_text = f"{check_text} {bullet.deadline}"

    # Check numbers/dates/percentages overlap (skip U-codes if accidentally in text)
    text_without_ucodes = _CODE_CLEAN_RE.sub("", check_text)
    unmatched_nums = [
        tok
        for tok in _extract_numeric_tokens(text_without_ucodes)
        if not _number_appears_in_source(tok, source_text)
    ]
    if unmatched_nums:
        issues.append(f"Unmatched numeric/date values: {', '.join(unmatched_nums[:4])}")

    if isinstance(bullet, ActionItem) and bullet.owner:
        if not _owner_appears_in_sources(bullet.owner, cited_utts):
            issues.append(f"Owner '{bullet.owner}' not found in cited utterances")

    if issues:
        status: VerificationStatus = "partial"
        note = "; ".join(issues) + "."
    else:
        status = "supported"
        note = None

    updated = bullet.model_copy(
        update={
            "utterance_codes": valid_codes,
            "source_spans": spans,
            "verification_status": status,
            "verification_note": note,
        }
    )
    return updated, len(invalid_codes)


def _iter_all_bullets(doc: MinutesDocument) -> list[BulletItem]:
    return [
        *doc.for_you,
        *doc.decisions,
        *doc.action_items,
        *doc.risks_and_questions,
        *doc.other_topics,
    ]


def _compute_metrics(
    doc: MinutesDocument,
    *,
    total_before_strict: int,
    dropped_unsupported_count: int,
    invalid_citations_removed: int,
    llm_verification_enabled: bool,
    strict_verification: bool,
) -> dict[str, Any]:
    all_bullets = _iter_all_bullets(doc)
    total = len(all_bullets)
    supported = sum(1 for b in all_bullets if b.verification_status == "supported")
    partial = sum(1 for b in all_bullets if b.verification_status == "partial")
    unsupported = sum(1 for b in all_bullets if b.verification_status == "unsupported")
    with_spans = sum(1 for b in all_bullets if b.source_spans)

    grounding_rate = round(with_spans / total, 4) if total > 0 else 1.0
    supported_rate = round(supported / total, 4) if total > 0 else 1.0

    return {
        "total_bullets_before_strict": total_before_strict,
        "total_bullets": total,
        "supported_count": supported,
        "partial_count": partial,
        "unsupported_count": unsupported,
        "dropped_unsupported_count": dropped_unsupported_count,
        "invalid_citations_removed": invalid_citations_removed,
        "grounding_rate": grounding_rate,
        "supported_rate": supported_rate,
        "llm_verification_enabled": llm_verification_enabled,
        "strict_verification": strict_verification,
    }


def _apply_strict_filter(doc: MinutesDocument) -> tuple[MinutesDocument, int]:
    before = len(_iter_all_bullets(doc))
    filtered = doc.model_copy(
        update={
            "for_you": [b for b in doc.for_you if b.verification_status != "unsupported"],
            "decisions": [b for b in doc.decisions if b.verification_status != "unsupported"],
            "action_items": [
                b for b in doc.action_items if b.verification_status != "unsupported"
            ],
            "risks_and_questions": [
                b for b in doc.risks_and_questions if b.verification_status != "unsupported"
            ],
            "other_topics": [
                b for b in doc.other_topics if b.verification_status != "unsupported"
            ],
        }
    )
    after = len(_iter_all_bullets(filtered))
    return filtered, before - after


def ground_and_verify_deterministic(
    doc: MinutesDocument,
    utterances: Sequence[Utterance],
    *,
    strict_verification: bool = False,
) -> tuple[MinutesDocument, dict[str, Any]]:
    """Run Stage 1 deterministic citation grounding and entity/number verification (~0 ms)."""
    utt_map = {u.utterance_code.upper(): u for u in utterances}
    invalid_removed = 0

    def _verify_list(items: list[Any]) -> list[Any]:
        nonlocal invalid_removed
        verified: list[Any] = []
        for item in items:
            updated, bad_cnt = _verify_single_bullet_stage1(item, utt_map)
            invalid_removed += bad_cnt
            verified.append(updated)
        return verified

    stage1_doc = doc.model_copy(
        update={
            "for_you": _verify_list(doc.for_you),
            "decisions": _verify_list(doc.decisions),
            "action_items": _verify_list(doc.action_items),
            "risks_and_questions": _verify_list(doc.risks_and_questions),
            "other_topics": _verify_list(doc.other_topics),
        }
    )
    total_before = len(_iter_all_bullets(stage1_doc))
    dropped = 0
    final_doc = stage1_doc
    if strict_verification:
        final_doc, dropped = _apply_strict_filter(stage1_doc)

    metrics = _compute_metrics(
        final_doc,
        total_before_strict=total_before,
        dropped_unsupported_count=dropped,
        invalid_citations_removed=invalid_removed,
        llm_verification_enabled=False,
        strict_verification=strict_verification,
    )
    return final_doc, metrics


async def _run_llm_faithfulness_stage2(
    doc: MinutesDocument,
    utt_map: dict[str, Utterance],
    llm: LLMClient,
    *,
    model: str | None,
    num_ctx: int,
    think: bool | None,
) -> MinutesDocument:
    """Run batched Stage 2 LLM faithfulness verification on bullets that passed Stage 1."""
    # Deduplicate check requests by bullet.id while preserving all bullets with spans.
    candidates: list[BulletItem] = [
        b
        for b in _iter_all_bullets(doc)
        if b.source_spans and b.verification_status != "unsupported"
    ]
    if not candidates:
        return doc

    judgments_by_id: dict[str, _BulletJudgment] = {}
    for start in range(0, len(candidates), _VERIFY_BATCH_SIZE):
        batch = candidates[start : start + _VERIFY_BATCH_SIZE]
        valid_ids = {b.id for b in batch}

        blocks: list[str] = []
        for bullet in batch:
            cited_lines = []
            for code in bullet.utterance_codes:
                utt = utt_map.get(code.upper())
                if utt is not None:
                    cited_lines.append(f"  [{utt.utterance_code}] {utt.speaker}: {utt.text}")
            extra = ""
            if isinstance(bullet, ActionItem):
                extra = f" | owner={bullet.owner or '-'} | deadline={bullet.deadline or '-'}"
            blocks.append(
                f"Bullet id={bullet.id} | type={bullet.fact_type}: {bullet.text}{extra}\n"
                f"Cited utterances:\n" + "\n".join(cited_lines)
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a strict faithfulness verifier for meeting minutes.\n"
                    "For each bullet, compare it ONLY against its cited utterances and assign:\n"
                    "- `supported`: every claim, owner, number, and deadline is directly backed by "
                    "the cited utterances.\n"
                    "- `partial`: core claim is supported, but a detail (owner, deadline, metric, "
                    "or nuance) is imprecise or weakly implied.\n"
                    "- `unsupported`: contradicts the cited utterances or invents unsupported "
                    "claims.\n"
                    "Special rule for `open_question` and `risk` bullets:\n"
                    "- An `open_question` or `risk` bullet is `supported` if the cited utterance "
                    "raises, asks, or mentions that question/concern — it does NOT need to contain "
                    "an answer or resolution.\n"
                    "Note formatting rules:\n"
                    "- Write `note` in the SAME language as the bullet (`Polish` for Polish "
                    "bullets, `English` for English bullets) in at most 1 concise sentence "
                    "(under 20 words).\n"
                    "- Leave `note` empty when `status` is `supported`.\n"
                    "Return JSON with `judgments`: list of `{bullet_id, status, note}`."
                ),
            },
            {
                "role": "user",
                "content": "\n\n".join(blocks),
            },
        ]
        result = await llm.chat_json(
            messages,
            _BatchVerificationResult,
            temperature=0.05,
            num_ctx=num_ctx,
            model=model,
            think=think,
        )
        for judgment in result.judgments:
            if judgment.bullet_id in valid_ids:
                judgments_by_id[judgment.bullet_id] = judgment

    if not judgments_by_id:
        return doc

    def _merge_verdict(bullet: Any) -> Any:
        judgment = judgments_by_id.get(bullet.id)
        if judgment is None:
            return bullet

        stage1_status: VerificationStatus = bullet.verification_status
        llm_status: VerificationStatus = judgment.status

        # Combine conservatively: keep the stricter (higher severity) status.
        if _STATUS_SEVERITY[llm_status] >= _STATUS_SEVERITY[stage1_status]:
            final_status = llm_status
        else:
            final_status = stage1_status

        llm_note = judgment.note.strip()
        if bullet.verification_note and llm_note and llm_note not in bullet.verification_note:
            final_note: str | None = f"{bullet.verification_note} {llm_note}"
        elif final_status == "supported":
            final_note = llm_note or None
        else:
            final_note = llm_note or bullet.verification_note

        return bullet.model_copy(
            update={
                "verification_status": final_status,
                "verification_note": final_note,
            }
        )

    return doc.model_copy(
        update={
            "for_you": [_merge_verdict(b) for b in doc.for_you],
            "decisions": [_merge_verdict(b) for b in doc.decisions],
            "action_items": [_merge_verdict(b) for b in doc.action_items],
            "risks_and_questions": [_merge_verdict(b) for b in doc.risks_and_questions],
            "other_topics": [_merge_verdict(b) for b in doc.other_topics],
        }
    )


async def verify_minutes_document(
    doc: MinutesDocument,
    utterances: Sequence[Utterance],
    config: PipelineConfig,
    llm: LLMClient,
    *,
    model: str | None = None,
    num_ctx: int = 4096,
    think: bool | None = None,
) -> tuple[MinutesDocument, dict[str, Any]]:
    """Run 2-stage verification (deterministic Stage 1 + optional LLM Stage 2 + strict drop)."""
    stage1_doc, stage1_metrics = ground_and_verify_deterministic(
        doc,
        utterances,
        strict_verification=False,
    )
    utt_map = {u.utterance_code.upper(): u for u in utterances}

    verified_doc = stage1_doc
    if config.enable_llm_verification:
        verified_doc = await _run_llm_faithfulness_stage2(
            stage1_doc,
            utt_map,
            llm,
            model=model,
            num_ctx=num_ctx,
            think=think,
        )

    total_before = len(_iter_all_bullets(verified_doc))
    dropped = 0
    if config.strict_verification:
        verified_doc, dropped = _apply_strict_filter(verified_doc)

    metrics = _compute_metrics(
        verified_doc,
        total_before_strict=total_before,
        dropped_unsupported_count=dropped,
        invalid_citations_removed=stage1_metrics["invalid_citations_removed"],
        llm_verification_enabled=config.enable_llm_verification,
        strict_verification=config.strict_verification,
    )
    return verified_doc, metrics
