"""Stage 8: Two-stage grounding and anti-hallucination verification."""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from backend.app.llm.client import LLMClient, invoke_chat_json
from backend.app.models.schemas import (
    ActionItem,
    BulletItem,
    MinutesDocument,
    PipelineConfig,
    SourceSpan,
    Utterance,
    VerificationStatus,
)

_NUMBER_TOKEN_RE = re.compile(
    r"(?<!\d)(?:\d{1,3}(?:[\s\u00a0]\d{3})+|\d+(?:[.,:/-]\d+)*)"
    r"(?:%|\s*(?:tys\.?|tysięcy|tysiecy|tysiące|tysiace|mln|milion\w*|k(?![a-ząćęłńóśźż]))|(?![\d]))",
    flags=re.IGNORECASE,
)
_SCALE_NUM_RE = re.compile(
    r"(?<!\d)(\d{1,3}(?:[\s\u00a0]\d{3})+|\d+(?:[.,]\d+)?)"
    r"(?:\s*(tys\.?|tysięcy|tysiecy|tysiące|tysiace|mln|milion\w*|k(?![a-ząćęłńóśźż])))?",
    flags=re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]+")
_CODE_CLEAN_RE = re.compile(r"U\d{3,5}", flags=re.IGNORECASE)
_SUMMARY_META_COUNT_RE = re.compile(
    r"\(\s*\d+\s*\)|\b\d+\s+(?:action\s+item|risk|open\s+question|decision)(?:\(s\)|s)?\b",
    flags=re.IGNORECASE,
)

_WRITTEN_NUMBER_WORDS: dict[str, frozenset[str]] = {
    "1": frozenset(
        {
            "jeden",
            "jedna",
            "jedno",
            "jednego",
            "jednej",
            "jednym",
            "jedną",
            "pierwszy",
            "pierwsza",
            "pierwsze",
            "pierwszego",
            "pierwszej",
            "pierwszym",
            "pierwszą",
            "one",
            "first",
        }
    ),
    "2": frozenset(
        {
            "dwa",
            "dwie",
            "dwóch",
            "dwoch",
            "dwu",
            "dwóm",
            "dwom",
            "dwoma",
            "dwiema",
            "dwoje",
            "dwojga",
            "drugi",
            "druga",
            "drugie",
            "drugiego",
            "drugiej",
            "drugim",
            "drugą",
            "two",
            "second",
        }
    ),
    "3": frozenset(
        {
            "trzy",
            "trzech",
            "trzem",
            "trzema",
            "troje",
            "trojga",
            "trzeci",
            "trzecia",
            "trzecie",
            "trzeciego",
            "trzeciej",
            "trzecim",
            "trzecią",
            "three",
            "third",
        }
    ),
    "4": frozenset(
        {
            "cztery",
            "czterech",
            "czterem",
            "czterema",
            "czworo",
            "czwarty",
            "czwarta",
            "czwarte",
            "czwartego",
            "czwartej",
            "czwartym",
            "czwartą",
            "four",
            "fourth",
        }
    ),
    "5": frozenset(
        {
            "pięć",
            "piec",
            "pięciu",
            "pieciu",
            "pięcioma",
            "piecioma",
            "piąty",
            "piaty",
            "piąta",
            "piata",
            "piąte",
            "piate",
            "piątego",
            "piatego",
            "piątej",
            "piatej",
            "piątym",
            "piatym",
            "piątą",
            "five",
            "fifth",
        }
    ),
    "6": frozenset(
        {
            "sześć",
            "szesc",
            "sześciu",
            "szesciu",
            "sześcioma",
            "szescioma",
            "szósty",
            "szosty",
            "szósta",
            "szosta",
            "szóste",
            "szoste",
            "szóstego",
            "szostego",
            "szóstej",
            "szostej",
            "szóstym",
            "szostym",
            "szóstą",
            "six",
            "sixth",
        }
    ),
    "7": frozenset(
        {
            "siedem",
            "siedmiu",
            "siedmioma",
            "siódmy",
            "siodmy",
            "siódma",
            "siodma",
            "siódme",
            "siodme",
            "siódmego",
            "siodmego",
            "siódmej",
            "siodmej",
            "siódmym",
            "siodmym",
            "siódmą",
            "seven",
            "seventh",
        }
    ),
    "8": frozenset(
        {
            "osiem",
            "ośmiu",
            "osmiu",
            "ośmioma",
            "osmioma",
            "ósmy",
            "osmy",
            "ósma",
            "osma",
            "ósme",
            "osme",
            "ósmego",
            "osmego",
            "ósmej",
            "osmej",
            "ósmym",
            "osmym",
            "ósmą",
            "eight",
            "eighth",
        }
    ),
    "9": frozenset(
        {
            "dziewięć",
            "dziewiec",
            "dziewięciu",
            "dziewieciu",
            "dziewięcioma",
            "dziewiecioma",
            "dziewiąty",
            "dziewiaty",
            "dziewiąta",
            "dziewiata",
            "dziewiąte",
            "dziewiate",
            "dziewiątego",
            "dziewiatego",
            "dziewiątej",
            "dziewiatej",
            "dziewiątym",
            "dziewiatym",
            "dziewiątą",
            "nine",
            "ninth",
        }
    ),
    "10": frozenset(
        {
            "dziesięć",
            "dziesiec",
            "dziesięciu",
            "dziesieciu",
            "dziesięcioma",
            "dziesiecioma",
            "dziesiąty",
            "dziesiaty",
            "dziesiąta",
            "dziesiata",
            "dziesiąte",
            "dziesiate",
            "dziesiątego",
            "dziesiatego",
            "dziesiątej",
            "dziesiatej",
            "dziesiątym",
            "dziesiatym",
            "dziesiątą",
            "ten",
            "tenth",
        }
    ),
    "11": frozenset(
        {
            "jedenaście",
            "jedenascie",
            "jedenastu",
            "jedenastoma",
            "jedenasty",
            "jedenasta",
            "jedenaste",
            "jedenastego",
            "jedenastej",
            "jedenastym",
            "jedenastą",
            "eleven",
            "eleventh",
        }
    ),
    "12": frozenset(
        {
            "dwanaście",
            "dwanascie",
            "dwunastu",
            "dwunastoma",
            "dwunasty",
            "dwunasta",
            "dwunaste",
            "dwunastego",
            "dwunastej",
            "dwunastym",
            "dwunastą",
            "twelve",
            "twelfth",
        }
    ),
}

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

_VERIFY_BATCH_SIZE = 20
_SELECTIVE_OVERLAP_THRESHOLD = 0.40

_OVERLAP_STOPWORDS = frozenset(
    {
        # Polish stopwords
        "aby",
        "ale",
        "albo",
        "bez",
        "będzie",
        "bedzie",
        "być",
        "byc",
        "był",
        "byl",
        "była",
        "byla",
        "było",
        "bylo",
        "czy",
        "dla",
        "gdzie",
        "jak",
        "jako",
        "jego",
        "jej",
        "jest",
        "jeszcze",
        "już",
        "juz",
        "kiedy",
        "który",
        "ktory",
        "która",
        "ktora",
        "które",
        "ktore",
        "lub",
        "mają",
        "maja",
        "mamy",
        "może",
        "moze",
        "można",
        "mozna",
        "musi",
        "nad",
        "nam",
        "nas",
        "nie",
        "oraz",
        "pod",
        "przed",
        "przez",
        "przy",
        "się",
        "sie",
        "są",
        "sa",
        "tak",
        "tam",
        "tego",
        "tej",
        "ten",
        "też",
        "tez",
        "tym",
        "tylko",
        "więc",
        "wiec",
        "żeby",
        "zeby",
        # English stopwords
        "about",
        "after",
        "all",
        "also",
        "and",
        "are",
        "been",
        "before",
        "but",
        "can",
        "for",
        "from",
        "has",
        "have",
        "into",
        "its",
        "more",
        "not",
        "our",
        "out",
        "over",
        "should",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
        "this",
        "was",
        "were",
        "what",
        "when",
        "which",
        "will",
        "with",
        "would",
    }
)


class _BulletJudgment(BaseModel):
    idx: int
    status: Literal["supported", "partial", "unsupported"]
    note: str = ""

    @field_validator("note", mode="before")
    @classmethod
    def _coerce_note(cls, value: Any) -> str:
        return "" if value is None else str(value)


class _BatchVerificationResult(BaseModel):
    judgments: list[_BulletJudgment] = Field(default_factory=list)


def _content_overlap_score(bullet_text: str, cited_utts: Sequence[Utterance]) -> float:
    """Stage 1.5 deterministic stem-aware content-word overlap against cited utterances (~1 ms)."""
    if not cited_utts:
        return 0.0
    cleaned_bullet = _CODE_CLEAN_RE.sub("", bullet_text.lower())
    bullet_tokens = [
        tok
        for tok in _WORD_RE.findall(cleaned_bullet)
        if (len(tok) >= 3 or any(ch.isdigit() for ch in tok)) and tok not in _OVERLAP_STOPWORDS
    ]
    if not bullet_tokens:
        return 1.0

    source_combined = " ".join(f"{u.speaker} {u.text}" for u in cited_utts).lower()
    source_tokens = set(_WORD_RE.findall(source_combined))
    if not source_tokens:
        return 0.0

    source_stems = {tok[:4] for tok in source_tokens if len(tok) >= 4}
    unique_bullet_tokens = list(dict.fromkeys(bullet_tokens))

    matched = 0.0
    for tok in unique_bullet_tokens:
        if tok in source_tokens:
            matched += 1.0
        elif len(tok) >= 4 and tok[:4] in source_stems:
            matched += 0.85

    return max(0.0, min(1.0, matched / len(unique_bullet_tokens)))


def _bullet_dedup_key(bullet: BulletItem) -> tuple[str, tuple[str, ...]]:
    return (bullet.text.strip().lower(), tuple(bullet.utterance_codes))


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


def _parse_scaled_number(text: str) -> tuple[float, float] | None:
    """Parse ``(raw_value, multiplier)`` for numeric tokens with optional tys./k/mln scale."""
    stripped = text.strip().rstrip("%").strip()
    if not stripped or any(ch in stripped for ch in (":", "/", "-")):
        return None
    match = _SCALE_NUM_RE.fullmatch(stripped)
    if not match:
        return None
    raw_num = match.group(1).replace(" ", "").replace("\u00a0", "").replace(",", ".")
    unit = (match.group(2) or "").strip().lower()
    try:
        val = float(raw_num)
    except ValueError:
        return None
    if unit.startswith("tys") or unit == "k":
        return val, 1_000.0
    if unit.startswith("mln") or unit.startswith("milion"):
        return val, 1_000_000.0
    return val, 1.0


def _extract_source_scaled_values(source_text: str) -> set[float]:
    values: set[float] = set()
    for match in _SCALE_NUM_RE.finditer(source_text):
        raw_num = match.group(1).replace(" ", "").replace("\u00a0", "").replace(",", ".")
        unit = (match.group(2) or "").strip().lower()
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if unit.startswith("tys") or unit == "k":
            values.add(val * 1_000.0)
            values.add(val)
        elif unit.startswith("mln") or unit.startswith("milion"):
            values.add(val * 1_000_000.0)
            values.add(val)
        else:
            values.add(val)
    return values


def _has_numeric_boundary_match(needle: str, haystack: str) -> bool:
    return bool(re.search(rf"(?<!\d){re.escape(needle)}(?!\d)", haystack))


def _number_appears_in_source(token: str, source_text: str) -> bool:
    source_norm = source_text.lower()
    tok_lower = token.lower().strip()
    if not tok_lower:
        return True

    # Strict numeric boundaries (?<!\d)...(?!\d) prevent "2" from matching "2024" or "42".
    variants = {
        tok_lower,
        tok_lower.replace(",", "."),
        tok_lower.replace(".", ","),
    }
    for variant in variants:
        if _has_numeric_boundary_match(variant, source_norm):
            return True

    compact_source = re.sub(r"[\s\u00a0_]+", "", source_norm)
    compact_tok = re.sub(r"[\s\u00a0_]+", "", tok_lower)
    for variant in {
        compact_tok,
        compact_tok.replace(",", "."),
        compact_tok.replace(".", ","),
    }:
        if _has_numeric_boundary_match(variant, compact_source):
            return True

    # Scaled numeric equivalence (10 000 <-> 10 tysięcy / 10 tys. / 10k, 1.5 mln <-> 1 500 000)
    parsed = _parse_scaled_number(tok_lower)
    if parsed is not None:
        val, mult = parsed
        if mult > 1.0 or val >= 1000.0:
            target_val = val * mult
            source_vals = _extract_source_scaled_values(source_norm)
            tol = max(1e-3, 1e-4 * max(abs(target_val), 1.0))
            if any(abs(target_val - sv) <= tol for sv in source_vals):
                return True

    # Percentage tokens (e.g. "42%", "3,1%") also match numeric core in "42 procent" / "18 percent"
    core = tok_lower[:-1].strip() if tok_lower.endswith("%") else tok_lower
    if tok_lower.endswith("%") and core:
        core_variants = {
            core,
            core.replace(",", "."),
            core.replace(".", ","),
        }
        for variant in core_variants:
            if _has_numeric_boundary_match(variant, source_norm):
                return True
        compact_core = re.sub(r"[\s\u00a0_]+", "", core)
        if _has_numeric_boundary_match(compact_core, compact_source):
            return True

    # Written-out Polish & English cardinal/ordinal numbers for 1..12
    written_forms = _WRITTEN_NUMBER_WORDS.get(core)
    if written_forms:
        source_words = set(_WORD_RE.findall(source_norm))
        if written_forms & source_words:
            return True

    return False


def _polish_owner_stems(tok: str) -> set[str]:
    """Generate comparable stems with Polish fleeting-e (Marek->Mark, Tomek->Tomk, Paweł->Pawł)."""
    stems: set[str] = set()
    if len(tok) >= 4:
        stems.add(tok[:4])
    if len(tok) >= 5 and tok.endswith("ek"):
        stems.add(tok[:-2] + "k")
    if len(tok) >= 5 and tok.endswith(("eł", "el")):
        stems.add(tok[:-2] + tok[-1])
    if len(tok) >= 5 and tok.endswith("er"):
        stems.add(tok[:-2] + "r")
    return stems


def _owner_appears_in_sources(owner: str, cited_utts: Sequence[Utterance]) -> bool:
    cleaned = owner.strip().lower()
    if not cleaned or cleaned in _GENERIC_OWNERS:
        return True

    combined = " ".join(f"{u.speaker} {u.text}" for u in cited_utts).lower()
    if cleaned in combined:
        return True

    owner_tokens = [tok for tok in _WORD_RE.findall(cleaned) if len(tok) >= 2]
    source_tokens = set(_WORD_RE.findall(combined))
    source_stems: set[str] = set()
    for src in source_tokens:
        source_stems.update(_polish_owner_stems(src))

    for tok in owner_tokens:
        if tok in source_tokens:
            return True
        tok_stems = _polish_owner_stems(tok)
        if tok_stems and any(
            any(src.startswith(stem) for stem in tok_stems)
            for src in source_tokens
            if len(src) >= 4
        ):
            return True
        if tok_stems & source_stems:
            return True
    return False


def _make_source_span(utt: Utterance) -> SourceSpan:
    return SourceSpan(
        utterance_code=utt.utterance_code,
        speaker=utt.speaker,
        start_sec=utt.start_sec,
        end_sec=utt.end_sec,
        start_char=utt.start_char,
        end_char=utt.end_char,
        quote=_extract_quote(utt.text),
    )


def _verify_single_bullet_stage1(
    bullet: BulletItem,
    utt_map: dict[str, Utterance],
    *,
    utt_by_seq: dict[int, Utterance] | None = None,
    output_language: str = "en",
) -> tuple[BulletItem, int]:
    """Deterministic Stage 1 grounding and entity/number/date verification for one bullet."""
    is_pl = output_language.lower().startswith("pl")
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

    cited_utts: list[Utterance] = [utt_map[code] for code in valid_codes]
    spans: list[SourceSpan] = [_make_source_span(utt) for utt in cited_utts]

    if not valid_codes:
        if is_pl:
            note = (
                f"Nieprawidłowe cytowania źródłowe: {', '.join(invalid_codes)}."
                if invalid_codes
                else "Brak cytowań źródłowych."
            )
        else:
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
        if is_pl:
            issues.append(f"Usunięto nieprawidłowe cytowania: {', '.join(invalid_codes)}")
        else:
            issues.append(f"Removed invalid citations: {', '.join(invalid_codes)}")

    source_text = " ".join(f"{u.speaker}: {u.text}" for u in cited_utts)
    check_text = bullet.text
    if isinstance(bullet, ActionItem) and bullet.deadline:
        check_text = f"{check_text} {bullet.deadline}"

    # Check numbers/dates/percentages overlap (skip U-codes if accidentally in text)
    text_without_ucodes = _CODE_CLEAN_RE.sub("", check_text)
    numeric_tokens = _extract_numeric_tokens(text_without_ucodes)
    unmatched_nums = [
        tok for tok in numeric_tokens if not _number_appears_in_source(tok, source_text)
    ]
    owner_missing = (
        isinstance(bullet, ActionItem)
        and bool(bullet.owner)
        and not _owner_appears_in_sources(bullet.owner, cited_utts)
    )

    # Check seq_index - 1 adjacent turn context when a number or owner comes from the
    # immediately preceding question/turn, auto-attaching its citation/span when grounded there.
    if utt_by_seq and (unmatched_nums or owner_missing):
        attached_prev: list[Utterance] = []
        for utt in list(cited_utts):
            prev_utt = utt_by_seq.get(utt.seq_index - 1)
            if prev_utt is None:
                continue
            prev_code = prev_utt.utterance_code.upper()
            if prev_code in seen_valid:
                continue
            prev_text = f"{prev_utt.speaker}: {prev_utt.text}"
            resolves_num = any(
                _number_appears_in_source(tok, prev_text) for tok in unmatched_nums
            )
            resolves_owner = (
                owner_missing
                and isinstance(bullet, ActionItem)
                and bool(bullet.owner)
                and _owner_appears_in_sources(bullet.owner, [prev_utt])
            )
            if resolves_num or resolves_owner:
                seen_valid.add(prev_code)
                attached_prev.append(prev_utt)

        if attached_prev:
            cited_utts = sorted(
                [*cited_utts, *attached_prev],
                key=lambda u: u.seq_index,
            )
            valid_codes = [u.utterance_code for u in cited_utts]
            spans = [_make_source_span(u) for u in cited_utts]
            source_text = " ".join(f"{u.speaker}: {u.text}" for u in cited_utts)
            unmatched_nums = [
                tok for tok in numeric_tokens if not _number_appears_in_source(tok, source_text)
            ]
            owner_missing = (
                isinstance(bullet, ActionItem)
                and bool(bullet.owner)
                and not _owner_appears_in_sources(bullet.owner, cited_utts)
            )

    if unmatched_nums:
        if is_pl:
            issues.append(
                f"Niepotwierdzona wartość lub data w cytowanym fragmencie: "
                f"{', '.join(unmatched_nums[:4])}"
            )
        else:
            issues.append(f"Unmatched numeric/date values: {', '.join(unmatched_nums[:4])}")

    if owner_missing and isinstance(bullet, ActionItem) and bullet.owner:
        if is_pl:
            issues.append(
                f"Właściciel '{bullet.owner}' nie występuje w cytowanych wypowiedziach"
            )
        else:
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


def _deduplicate_bullets_for_metrics(doc: MinutesDocument) -> list[BulletItem]:
    """Deduplicate identical bullets shown in both ``for_you`` and a global section."""
    by_key: dict[tuple[str, tuple[str, ...]], BulletItem] = {}
    for bullet in _iter_all_bullets(doc):
        key = _bullet_dedup_key(bullet)
        existing = by_key.get(key)
        if existing is None or (
            _STATUS_SEVERITY[bullet.verification_status]
            > _STATUS_SEVERITY[existing.verification_status]
        ):
            by_key[key] = bullet
    return list(by_key.values())


def _check_executive_summary_numbers(
    executive_summary: str,
    utterances: Sequence[Utterance],
) -> list[str]:
    """Stage-1 numeric/date grounding check on ``executive_summary`` against the full transcript."""
    if not executive_summary.strip() or not utterances:
        return []
    full_source = " ".join(f"{u.speaker}: {u.text}" for u in utterances)
    cleaned_summary = _SUMMARY_META_COUNT_RE.sub("", _CODE_CLEAN_RE.sub("", executive_summary))
    return [
        tok
        for tok in _extract_numeric_tokens(cleaned_summary)
        if not _number_appears_in_source(tok, full_source)
    ]


def _compute_metrics(
    doc: MinutesDocument,
    *,
    total_before_strict: int,
    dropped_unsupported_count: int,
    invalid_citations_removed: int,
    llm_verification_enabled: bool,
    strict_verification: bool,
    executive_summary_unmatched_numbers: list[str] | None = None,
) -> dict[str, Any]:
    all_bullets = _deduplicate_bullets_for_metrics(doc)
    total = len(all_bullets)
    supported = sum(1 for b in all_bullets if b.verification_status == "supported")
    partial = sum(1 for b in all_bullets if b.verification_status == "partial")
    unsupported = sum(1 for b in all_bullets if b.verification_status == "unsupported")
    with_spans = sum(1 for b in all_bullets if b.source_spans)

    grounding_rate = round(with_spans / total, 4) if total > 0 else 1.0
    supported_rate = round(supported / total, 4) if total > 0 else 1.0
    exec_unmatched = list(executive_summary_unmatched_numbers or [])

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
        "executive_summary_unmatched_numbers": exec_unmatched,
        "executive_summary_grounded": len(exec_unmatched) == 0,
    }


def _apply_strict_filter(doc: MinutesDocument) -> tuple[MinutesDocument, int]:
    before = len(_deduplicate_bullets_for_metrics(doc))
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
    after = len(_deduplicate_bullets_for_metrics(filtered))
    return filtered, before - after


def ground_and_verify_deterministic(
    doc: MinutesDocument,
    utterances: Sequence[Utterance],
    *,
    strict_verification: bool = False,
) -> tuple[MinutesDocument, dict[str, Any]]:
    """Run Stage 1 deterministic citation grounding and entity/number verification (~0 ms)."""
    utt_map = {u.utterance_code.upper(): u for u in utterances}
    utt_by_seq = {u.seq_index: u for u in utterances}
    invalid_removed = 0

    def _verify_list(items: list[Any]) -> list[Any]:
        nonlocal invalid_removed
        verified: list[Any] = []
        for item in items:
            updated, bad_cnt = _verify_single_bullet_stage1(
                item,
                utt_map,
                utt_by_seq=utt_by_seq,
                output_language=doc.output_language,
            )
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
    exec_unmatched = _check_executive_summary_numbers(stage1_doc.executive_summary, utterances)
    total_before = len(_deduplicate_bullets_for_metrics(stage1_doc))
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
        executive_summary_unmatched_numbers=exec_unmatched,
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
    num_gpu: int | None = None,
    num_thread: int | None = None,
    selective: bool = True,
    source_fact_texts: Collection[str] | None = None,
) -> tuple[MinutesDocument, int, int]:
    """Run deduplicated, optionally selective Stage 2 LLM faithfulness verification."""
    normalized_source_facts: set[str] | None = (
        {text.strip().lower() for text in source_fact_texts if text.strip()}
        if source_fact_texts is not None
        else None
    )

    # Deduplicate identical bullets across sections (e.g. for_you + decisions/risks)
    # by (normalized_text, tuple(utterance_codes)) so each unique claim is checked at most once.
    unique_by_key: dict[tuple[str, tuple[str, ...]], BulletItem] = {}
    key_has_partial: dict[tuple[str, tuple[str, ...]], bool] = {}

    for bullet in _iter_all_bullets(doc):
        if not bullet.source_spans or bullet.verification_status == "unsupported":
            continue
        key = _bullet_dedup_key(bullet)
        if key not in unique_by_key:
            unique_by_key[key] = bullet
            key_has_partial[key] = bullet.verification_status == "partial"
        else:
            # Prefer ActionItem over BulletItem so owner/deadline are always verified in Stage 2.
            if isinstance(bullet, ActionItem) and not isinstance(unique_by_key[key], ActionItem):
                unique_by_key[key] = bullet
            if bullet.verification_status == "partial":
                key_has_partial[key] = True

    if not unique_by_key:
        return doc, 0, 0

    candidates: list[tuple[tuple[str, tuple[str, ...]], BulletItem]] = []
    skipped_count = 0
    for key, bullet in unique_by_key.items():
        if selective:
            cited_utts = [
                utt_map[code.upper()]
                for code in bullet.utterance_codes
                if code.upper() in utt_map
            ]
            overlap = _content_overlap_score(bullet.text, cited_utts)
            is_rewritten = (
                normalized_source_facts is not None
                and bullet.text.strip().lower() not in normalized_source_facts
            )
            needs_llm = (
                key_has_partial[key]
                or overlap < _SELECTIVE_OVERLAP_THRESHOLD
                or is_rewritten
            )
            if not needs_llm:
                skipped_count += 1
                continue
        candidates.append((key, bullet))

    if not candidates:
        return doc, 0, skipped_count

    system_prompt = (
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
        "Return JSON with `judgments`: list of `{idx, status, note}` for each 1-based "
        "bullet number `idx`."
    )

    judgments_by_key: dict[tuple[str, tuple[str, ...]], _BulletJudgment] = {}
    for start in range(0, len(candidates), _VERIFY_BATCH_SIZE):
        batch = candidates[start : start + _VERIFY_BATCH_SIZE]

        blocks: list[str] = []
        for idx, (_key, bullet) in enumerate(batch, start=1):
            cited_lines = []
            for code in bullet.utterance_codes:
                utt = utt_map.get(code.upper())
                if utt is not None:
                    cited_lines.append(f"  [{utt.utterance_code}] {utt.speaker}: {utt.text}")
            extra = ""
            if isinstance(bullet, ActionItem):
                extra = f" | owner={bullet.owner or '-'} | deadline={bullet.deadline or '-'}"
            blocks.append(
                f"Bullet #{idx} | type={bullet.fact_type}: {bullet.text}{extra}\n"
                f"Cited utterances:\n" + "\n".join(cited_lines)
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n\n".join(blocks)},
        ]
        result = await invoke_chat_json(
            llm,
            messages,
            _BatchVerificationResult,
            temperature=0.05,
            num_ctx=num_ctx,
            model=model,
            think=think,
            num_gpu=num_gpu,
            num_thread=num_thread,
        )
        for judgment in result.judgments:
            if 1 <= judgment.idx <= len(batch):
                key = batch[judgment.idx - 1][0]
                judgments_by_key[key] = judgment

    if not judgments_by_key:
        return doc, len(candidates), skipped_count

    def _merge_verdict(bullet: Any) -> Any:
        judgment = judgments_by_key.get(_bullet_dedup_key(bullet))
        if judgment is None:
            return bullet

        stage1_status: VerificationStatus = bullet.verification_status
        llm_status: VerificationStatus = judgment.status
        note_lower = (bullet.verification_note or "").lower()
        has_invalid_citation_note = (
            "invalid citation" in note_lower or "nieprawidłowe cytowania" in note_lower
        )

        # Allow Stage-2 LLM `supported` to clear a soft Stage-1 `partial` (heuristic numeric/owner
        # warning without removed invalid citations); otherwise keep the stricter status.
        if (
            stage1_status == "partial"
            and llm_status == "supported"
            and not has_invalid_citation_note
        ):
            final_status: VerificationStatus = "supported"
            final_note: str | None = None
        else:
            if _STATUS_SEVERITY[llm_status] >= _STATUS_SEVERITY[stage1_status]:
                final_status = llm_status
            else:
                final_status = stage1_status

            llm_note = judgment.note.strip()
            if bullet.verification_note and llm_note and llm_note not in bullet.verification_note:
                final_note = f"{bullet.verification_note} {llm_note}"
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

    updated_doc = doc.model_copy(
        update={
            "for_you": [_merge_verdict(b) for b in doc.for_you],
            "decisions": [_merge_verdict(b) for b in doc.decisions],
            "action_items": [_merge_verdict(b) for b in doc.action_items],
            "risks_and_questions": [_merge_verdict(b) for b in doc.risks_and_questions],
            "other_topics": [_merge_verdict(b) for b in doc.other_topics],
        }
    )
    return updated_doc, len(candidates), skipped_count


async def verify_minutes_document(
    doc: MinutesDocument,
    utterances: Sequence[Utterance],
    config: PipelineConfig,
    llm: LLMClient,
    *,
    model: str | None = None,
    num_ctx: int = 4096,
    think: bool | None = None,
    num_gpu: int | None = None,
    num_thread: int | None = None,
    source_fact_texts: Collection[str] | None = None,
) -> tuple[MinutesDocument, dict[str, Any]]:
    """Run 2-stage verification (deterministic Stage 1 + Stage 1.5 + optional LLM Stage 2)."""
    stage1_doc, stage1_metrics = ground_and_verify_deterministic(
        doc,
        utterances,
        strict_verification=False,
    )
    utt_map = {u.utterance_code.upper(): u for u in utterances}

    verified_doc = stage1_doc
    stage2_verified_count = 0
    stage2_skipped_count = 0
    if config.enable_llm_verification:
        selective = bool(getattr(config, "selective_llm_verification", True))
        verified_doc, stage2_verified_count, stage2_skipped_count = (
            await _run_llm_faithfulness_stage2(
                stage1_doc,
                utt_map,
                llm,
                model=model,
                num_ctx=num_ctx,
                think=think,
                num_gpu=num_gpu,
                num_thread=num_thread,
                selective=selective,
                source_fact_texts=source_fact_texts,
            )
        )

    total_before = len(_deduplicate_bullets_for_metrics(verified_doc))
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
        executive_summary_unmatched_numbers=stage1_metrics.get(
            "executive_summary_unmatched_numbers", []
        ),
    )
    metrics["stage2_verified_count"] = stage2_verified_count
    metrics["stage2_skipped_count"] = stage2_skipped_count
    return verified_doc, metrics
