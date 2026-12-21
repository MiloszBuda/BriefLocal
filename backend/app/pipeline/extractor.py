"""Stage 3 (Map): Role-agnostic structured fact extraction per transcript chunk."""

from __future__ import annotations

import re
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from backend.app.llm.client import LLMClient, invoke_chat_json
from backend.app.models.schemas import Chunk, ExtractedFact, FactType, GlossaryTerm

_CODE_CLEAN_RE = re.compile(r"U\d{3,5}", flags=re.IGNORECASE)
_CHUNK_LINE_RE = re.compile(
    r"^\[(U\d{3,5})\]\s*(?:\[\d{2}:\d{2}:\d{2}\]\s*)?([^:\n]{1,80}?)\s*:\s*(.+)$",
    flags=re.IGNORECASE,
)

_NON_OWNER_STARTERS = frozenset(
    {
        "decyzja",
        "ustalono",
        "ustalenie",
        "ryzyko",
        "pytanie",
        "zadanie",
        "akcja",
        "wdrożenie",
        "wdrozenie",
        "release",
        "klient",
        "zarząd",
        "zarzad",
        "plan",
        "jeśli",
        "jesli",
        "dla",
        "przed",
        "po",
        "do",
        "na",
        "od",
        "przy",
        "pod",
        "brak",
        "trzeba",
        "należy",
        "nalezy",
        "można",
        "mozna",
        "musimy",
        "mamy",
        "potrzebujemy",
        "będziemy",
        "bedziemy",
        "zatwierdzamy",
        "wdrażamy",
        "wdrazamy",
        "the",
        "we",
        "our",
        "this",
        "that",
        "there",
        "need",
        "must",
        "should",
        "decision",
        "action",
        "task",
        "risk",
        "client",
        "customer",
        "system",
        "api",
        "database",
        "baza",
        "moduł",
        "modul",
        "projekt",
        "produkt",
        "harmonogram",
        "finpay",
        "pgbouncer",
        "blik",
        "postgresql",
        "kto",
        "ktoś",
        "ktos",
        "czy",
        "kiedy",
        "jak",
        "co",
        "gdzie",
        "wszyscy",
        "nikt",
        "who",
        "what",
        "when",
        "where",
        "someone",
        "anyone",
        "everybody",
        "everyone",
        "nobody",
    }
)

_ACTION_VERB_PATTERN = (
    r"(?:wyśle|wysle|prześle|przesle|przygotuje|ustali|wdroży|wdrozy|włączy|wlaczy|"
    r"doda|zaktualizuje|sprawdzi|zweryfikuje|dostarczy|zorganizuje|skoordynuje|"
    r"napisze|opracuje|utworzy|skonfiguruje|przetestuje|naprawi|zrobi|ogarnie|"
    r"przeprowadzi|przekaże|przekaze|skontaktuje|umówi|umowi|zatwierdzi|usunie|"
    r"ma\s+(?:za\s+zadanie|[a-ząćęłńóśźż]+(?:ć|c))|"
    r"musi\s+[a-ząćęłńóśźż]+|powinien\s+[a-ząćęłńóśźż]+|powinna\s+[a-ząćęłńóśźż]+|"
    r"zobowiązał(?:a)?\s+się|zobowiazal(?:a)?\s+sie|zajmie\s+się|zajmie\s+sie|"
    r"will\s+[a-z]+|needs\s+to\s+[a-z]+|has\s+to\s+[a-z]+|must\s+[a-z]+|"
    r"should\s+[a-z]+|is\s+responsible\s+for|owns\b|shall\s+[a-z]+)"
)

_OWNER_WITH_ROLE_RE = re.compile(
    r"^\s*(?:(?:zadanie|akcja|task|action)\s*:\s*)?"
    r"([A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]{1,24}"
    r"(?:\s+[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]{1,24})?"
    r"\s*\([A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9/&.\- ]{2,30}\))"
    r"(?:\s+|$|[:,])"
)

_OWNER_BEFORE_VERB_RE = re.compile(
    r"^\s*(?:(?:zadanie|akcja|task|action)\s*:\s*)?"
    r"((?:Zespół|Zespol|Team)\s+[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9/\-]{2,24}|"
    r"[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]{1,24}"
    r"(?:\s+[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]{1,24})?)"
    r"\s+" + _ACTION_VERB_PATTERN,
    flags=re.UNICODE,
)

_FIRST_PERSON_COMMIT_RE = re.compile(
    r"\b(?:wyślę|wysle|prześlę|przesle|podeślę|podesle|przygotuję|ustalę|ustale|"
    r"wdrożę|wdroze|włączę|wlacze|dodam|zaktualizuję|sprawdzę|sprawdze|zweryfikuję|"
    r"dostarczę|dostarcze|zorganizuję|napiszę|napisze|opracuję|utworzę|utworze|"
    r"skonfiguruję|przetestuję|naprawię|naprawie|zrobię|zrobie|ogarnę|ogarne|"
    r"zajmę\s+się|zajme\s+sie|przekażę|przekaze|muszę|musze|potrzebuję|wezmę|wezme|"
    r"biorę|biore|porozmawiam|dowiozę|dowioze|umówię|umowie|skontaktuję\s+się|"
    r"zamknę|zamkne|spiszę|spisze|rozpiszę|rozpisze|wystawię|wystawie|"
    r"wyjaśnię|wyjasnie|dopilnuję|założę|zaloze|przejrzę|przejrze|poprawię|poprawie|"
    r"odezwę\s+się|odezwe\s+sie|wrzucę|wrzuce|zadbam|dam\s+zna[ćc]|"
    r"i\s+will|i'll|i\s+need\s+to|i\s+have\s+to|i'm\s+going\s+to|i\s+am\s+going\s+to)\b",
    flags=re.IGNORECASE,
)

_PL_WEEKDAYS = (
    r"poniedziałku|poniedziałkiem|poniedzialku|poniedzialkiem|"
    r"wtorku|wtorkiem|środy|srody|środą|sroda|"
    r"czwartku|czwartkiem|piątku|piatku|piątkiem|piatkiem|"
    r"soboty|sobotą|sobota|niedzieli|niedzielą|niedziela|weekendu|weekendem"
)
_PL_WEEKDAYS_ACC = (
    r"poniedziałek|poniedzialek|wtorek|środę|srode|czwartek|"
    r"piątek|piatek|sobotę|sobote|niedzielę|niedziele"
)
_PL_MONTHS = (
    r"stycznia|lutego|marca|kwietnia|maja|czerwca|lipca|sierpnia|"
    r"września|wrzesnia|października|pazdziernika|listopada|grudnia"
)
_EN_WEEKDAYS = r"monday|tuesday|wednesday|thursday|friday|saturday|sunday"
_EN_MONTHS = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)

_DEADLINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # 1. Explicit Polish weekday + calendar date ("do czwartku 10 października")
    re.compile(
        rf"\b(?:do|przed|na)\s+(?:{_PL_WEEKDAYS})"
        rf"(?:,?\s+\d{{1,2}}\s+(?:{_PL_MONTHS})(?:\s+\d{{4}})?|"
        r",?\s+\d{1,2}[./-]\d{1,2}(?:[./-]\d{2,4})?)"
        r"(?:\s+(?:do\s+)?(?:godz\.?\s*)?\d{1,2}:\d{2})?\b",
        flags=re.IGNORECASE,
    ),
    # 2. Explicit Polish calendar date / quarter ("do 5 maja", "na 10.10", "do 2025-10-15", "do Q4")
    re.compile(
        rf"\b(?:do|przed|na)\s+(?:\d{{1,2}}\s+(?:{_PL_MONTHS})(?:\s+\d{{4}})?|"
        r"\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?|"
        r"Q[1-4](?:\s+\d{4})?)"
        r"(?:\s+(?:do\s+)?(?:godz\.?\s*)?\d{1,2}:\d{2})?\b",
        flags=re.IGNORECASE,
    ),
    # 3. Polish "w piątek" / "we wtorek" (+ optional date/time)
    re.compile(
        rf"\b(?:w|we)\s+(?:{_PL_WEEKDAYS_ACC})"
        rf"(?:,?\s+\d{{1,2}}\s+(?:{_PL_MONTHS})(?:\s+\d{{4}})?)?"
        r"(?:\s+(?:o|do)\s+(?:godz\.?\s*)?\d{1,2}:\d{2})?\b",
        flags=re.IGNORECASE,
    ),
    # 4. Polish "do czwartku", "przed piątkiem", "do poniedziałku do 15:00"
    re.compile(
        rf"\b(?:do|przed|na)\s+(?:{_PL_WEEKDAYS})"
        r"(?:\s+(?:do\s+)?(?:godz\.?\s*)?\d{1,2}:\d{2})?\b",
        flags=re.IGNORECASE,
    ),
    # 5. Polish: "do końca tygodnia / dnia / miesiąca / sprintu / Q3"
    re.compile(
        r"\b(?:do|przed|na)\s+końca\s+(?:dnia|tygodnia|miesiąca|miesiaca|kwartału|kwartalu|roku|sprintu|Q[1-4])\b",
        flags=re.IGNORECASE,
    ),
    # 6. Polish duration deadline: "w ciągu 2 dni"
    re.compile(
        r"\bw\s+ciągu\s+\d+\s+(?:dni|dnia|godzin|tygodni)\b",
        flags=re.IGNORECASE,
    ),
    # 7. English explicit/weekday deadlines ("by Friday at 5pm", "by Oct 15", "by 2025-10-15")
    re.compile(
        r"\b(?:by|before|until|due)\s+(?:"
        r"EOD|EOW|end\s+of\s+(?:day|week|month|quarter|sprint|Q[1-4])|"
        rf"(?:{_EN_WEEKDAYS})(?:,?\s+(?:(?:{_EN_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?|"
        rf"\d{{1,2}}\s+(?:{_EN_MONTHS})))?|"
        rf"(?:{_EN_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?|"
        rf"\d{{1,2}}\s+(?:{_EN_MONTHS})|"
        r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}(?:/\d{2,4})?|"
        r"tomorrow|today"
        r")(?:\s+(?:at\s+)?\d{1,2}(?::\d{2})?\s*(?:am|pm)?)?\b",
        flags=re.IGNORECASE,
    ),
    # 8. Bare explicit calendar date ("5 maja", "15 października 2025", "May 5", "5 May")
    re.compile(
        rf"\b(?:\d{{1,2}}\s+(?:{_PL_MONTHS})(?:\s+\d{{4}})?|"
        rf"(?:{_EN_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s+\d{{4}})?|"
        rf"\d{{1,2}}\s+(?:{_EN_MONTHS})(?:\s+\d{{4}})?)\b",
        flags=re.IGNORECASE,
    ),
    # 9. Polish relative day with preposition: "do jutra do 12:00", "do jutra", "na jutro"
    re.compile(
        r"\b(?:do|przed|na)\s+(?:jutra|jutro|dzisiaj|dziś|dzis)"
        r"(?:\s+(?:do\s+)?(?:godz\.?\s*)?\d{1,2}(?::\d{2})?)?\b",
        flags=re.IGNORECASE,
    ),
    # 10. Polish bare time with preposition ("do 12:00", "do godz. 15:30")
    re.compile(
        r"\b(?:do|przed|na)\s+(?:godz\.?\s*)?\d{1,2}:\d{2}\b",
        flags=re.IGNORECASE,
    ),
    # 11. Standalone PL/EN relative day fallback: "dziś", "dzisiaj", "jutro", "today", "tomorrow"
    re.compile(
        r"\b(?:dziś|dzis|dzisiaj|jutro|today|tomorrow)"
        r"(?:\s+(?:do\s+)?(?:godz\.?\s*)?\d{1,2}(?::\d{2})?)?\b",
        flags=re.IGNORECASE,
    ),
)


def require_all_properties_in_schema(schema: dict[str, Any]) -> None:
    """Ensure JSON Schema ``required`` lists every property so Ollama GBNF emits all fields."""
    props = schema.get("properties")
    if isinstance(props, dict):
        schema["required"] = list(props.keys())


class RawExtractedFact(BaseModel):
    """Compact schema requested from the LLM during per-chunk structured extraction.

    ``quote`` and ``topic_tags`` are intentionally omitted from the LLM schema and populated
    deterministically from source utterances and glossary terms, cutting extraction output
    tokens by ~45-55% while improving verbatim quote fidelity.

    All properties (including nullable ``owner`` and ``deadline``) are marked required
    in the exported JSON Schema via ``require_all_properties_in_schema`` so Ollama's
    GBNF grammar forces small local models (e.g. Qwen3 4B) to emit every field instead
    of taking a shorter grammar path and silently omitting ``owner``/``deadline``.
    """

    model_config = ConfigDict(json_schema_extra=require_all_properties_in_schema)

    fact_type: FactType
    content: str = Field(min_length=1)
    utterance_codes: list[str] = Field(min_length=1)
    owner: str | None = None
    deadline: str | None = None
    base_global_importance: float = Field(ge=0.0, le=1.0)


class ChunkExtractionResponse(BaseModel):
    """Structured JSON envelope returned by the LLM for a single chunk."""

    model_config = ConfigDict(json_schema_extra=require_all_properties_in_schema)

    facts: list[RawExtractedFact]


def format_glossary_for_prompt(glossary: list[GlossaryTerm]) -> str:
    """Format global + ad-hoc glossary terms for inclusion in extraction prompts."""
    if not glossary:
        return "None."
    lines = []
    for item in glossary:
        suffix = f" — {item.notes}" if item.notes else ""
        lines.append(f"- {item.term} = {item.expansion}{suffix}")
    return "\n".join(lines)


def sanitize_utterance_codes(
    raw_codes: list[str],
    valid_codes: set[str],
) -> list[str]:
    """Normalize and filter utterance codes strictly to those present in the source chunk."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in raw_codes:
        matches = _CODE_CLEAN_RE.findall(str(raw))
        for match in matches:
            code = match.upper()
            if code in valid_codes and code not in seen:
                seen.add(code)
                cleaned.append(code)
    return cleaned


_NULL_FIELD_SENTINELS = frozenset(
    {
        "none",
        "null",
        "n/a",
        "brak",
        "brak terminu",
        "brak danych",
        "-",
        "—",
        "–",
        "nieokreślony",
        "nieokreślona",
        "nieokreślone",
        "nieokreslony",
        "nieokreslona",
        "nieokreslone",
        "niepodany",
        "niepodana",
        "niepodane",
        "nie podano",
        "nieznany",
        "nieznana",
        "nieznane",
        "unspecified",
        "not specified",
        "unknown",
        "tbd",
    }
)

_DECISION_PREFIX_RE = re.compile(
    r"^(?:decyzja|decision)\s*[:\-–—]\s*",
    flags=re.IGNORECASE,
)

_FIRST_PERSON_WITH_OWNER_RE = re.compile(
    r"^([A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]{1,24}(?:\s*\([^)]{1,30}\))?)\s+"
    r"(?:biorę|biore|wezmę|wezme)\s+na\s+siebie(?:\s*[,:\-–—]\s*|\s+)",
    flags=re.IGNORECASE,
)

_FIRST_PERSON_LEAD_RE = re.compile(
    r"^(?:biorę|biore|wezmę|wezme)\s+na\s+siebie(?:\s*[,:\-–—]\s*|\s+)",
    flags=re.IGNORECASE,
)

_FIRST_PERSON_DATIVE_LEAK_RE = re.compile(
    r"\b(wysyła|wysyla|wyśle|wysle|prześle|przesle|przekaże|przekaze|"
    r"dostarczy|podeśle|podesle)\s+mi\b",
    flags=re.IGNORECASE,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_NUM_UNIT_RE = re.compile(
    r"(?<!\w)(\d{1,3}(?:[\s\u00a0]\d{3})+|\d+(?:[.,]\d+)?)\s*"
    r"(tys\.?|tysięcy|tysiecy|tysiące|tysiace|mln|milion\w*|k\b|%|procent\w*|"
    r"pln|zł\w*|zl\w*|usd|\$|eur|€|ms|milisekund\w*|req/s)?",
    flags=re.IGNORECASE,
)

_MONTH_QUARTER_CANON: tuple[tuple[str, str], ...] = (
    ("stycz", "m01"),
    ("jan", "m01"),
    ("lut", "m02"),
    ("feb", "m02"),
    ("marc", "m03"),
    ("mar", "m03"),
    ("kwiet", "m04"),
    ("apr", "m04"),
    ("maj", "m05"),
    ("may", "m05"),
    ("czerw", "m06"),
    ("jun", "m06"),
    ("lipc", "m07"),
    ("lipie", "m07"),
    ("jul", "m07"),
    ("sierp", "m08"),
    ("aug", "m08"),
    ("wrze", "m09"),
    ("sep", "m09"),
    ("paździ", "m10"),
    ("pazdzi", "m10"),
    ("oct", "m10"),
    ("listop", "m11"),
    ("nov", "m11"),
    ("grud", "m12"),
    ("dec", "m12"),
    ("q1", "q1"),
    ("q2", "q2"),
    ("q3", "q3"),
    ("q4", "q4"),
)

_SIMPLE_TOKEN_RE = re.compile(r"[a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{3,}")

_EXTRACT_STOPWORDS = frozenset(
    {
        "dla",
        "oraz",
        "przed",
        "przy",
        "przez",
        "jest",
        "będzie",
        "bedzie",
        "musi",
        "trzeba",
        "należy",
        "nalezy",
        "jako",
        "tego",
        "sprawie",
        "the",
        "and",
        "for",
        "with",
        "will",
        "from",
        "that",
        "this",
    }
)


def _normalize_optional_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = " ".join(value.split()).strip()
    if not stripped or stripped.lower() in _NULL_FIELD_SENTINELS:
        return None
    return stripped


def _strip_decision_prefix(content: str) -> str:
    """Remove redundant leading ``Decyzja:`` / ``Decision:`` labels from decision facts."""
    cleaned = _DECISION_PREFIX_RE.sub("", content.strip(), count=1).strip()
    if not cleaned:
        return content.strip()
    if cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def _clean_first_person_phrasing(content: str) -> str:
    """Rewrite leaked 1st-person speech ('biorę na siebie', 'wysyła mi') into neutral phrasing."""
    cleaned = content.strip()
    if not cleaned:
        return cleaned

    m_owner = _FIRST_PERSON_WITH_OWNER_RE.match(cleaned)
    if m_owner:
        owner_label = m_owner.group(1).strip()
        rest = cleaned[m_owner.end() :].strip()
        if rest:
            cleaned = f"{owner_label} odpowiada za {rest}"
    else:
        m_lead = _FIRST_PERSON_LEAD_RE.match(cleaned)
        if m_lead:
            rest = cleaned[m_lead.end() :].strip()
            if rest:
                cleaned = rest[0].upper() + rest[1:] if rest[0].islower() else rest

    cleaned = _FIRST_PERSON_DATIVE_LEAK_RE.sub(r"\1", cleaned)
    return cleaned


def _extract_scaled_numbers(text: str) -> tuple[set[float], set[float]]:
    """Return ``(all_values, significant_values)`` normalized across space/comma/tys./k/mln."""
    all_vals: set[float] = set()
    sig_vals: set[float] = set()
    for match in _NUM_UNIT_RE.finditer(text):
        raw_num = match.group(1).replace(" ", "").replace("\u00a0", "").replace(",", ".")
        unit = (match.group(2) or "").strip().lower()
        try:
            val = float(raw_num)
        except ValueError:
            continue
        all_vals.add(val)
        scaled: list[float] = [val]
        if unit.startswith("tys") or unit == "k":
            scaled.append(val * 1_000.0)
        elif unit.startswith("mln") or unit.startswith("milion"):
            scaled.append(val * 1_000_000.0)
        elif val >= 1000.0 and val % 1000.0 == 0.0:
            scaled.append(val / 1_000.0)
        elif val >= 1_000_000.0 and val % 1_000_000.0 == 0.0:
            scaled.append(val / 1_000_000.0)
        all_vals.update(scaled)

        has_currency_or_pct = bool(
            unit
            and (
                unit in {"%", "pln", "usd", "$", "eur", "€", "ms", "req/s"}
                or unit.startswith(("procent", "zł", "zl", "tys", "mln", "milion", "milisekund"))
            )
        )
        if val >= 10.0 or has_currency_or_pct:
            sig_vals.add(val)
    return all_vals, sig_vals


def _has_ungrounded_metric_number(content: str, chunk_text: str) -> bool:
    """Return True if a ``metric`` fact cites a significant number absent from ``chunk_text``."""
    fact_all, fact_sig = _extract_scaled_numbers(content)
    if not fact_sig:
        return False
    chunk_all, _ = _extract_scaled_numbers(chunk_text)
    if not chunk_all:
        return True

    for val in fact_sig:
        candidates = {val}
        if val >= 1000.0:
            candidates.add(val / 1_000.0)
        if val >= 1_000_000.0:
            candidates.add(val / 1_000_000.0)
        if val < 10_000.0:
            candidates.add(val * 1_000.0)
        matched = any(
            any(abs(cand - c_val) <= max(1e-3, 1e-4 * max(abs(cand), 1.0)) for c_val in chunk_all)
            for cand in candidates
        )
        if not matched:
            return True
    _ = fact_all
    return False


def _extract_month_quarter_tags(text: str | None) -> set[str]:
    if not text:
        return set()
    lowered = text.lower()
    tags: set[str] = set()
    for needle, canon in _MONTH_QUARTER_CANON:
        if needle.startswith("q"):
            if re.search(rf"(?<!\w){needle}(?!\w)", lowered):
                tags.add(canon)
        elif re.search(rf"(?<!\w){re.escape(needle)}", lowered):
            tags.add(canon)
    return tags


_CALENDAR_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_QUARTER_YEAR_RE = re.compile(
    r"\bQ([1-4])\s+(20\d{2})(?:\s+roku\b|\s+r\.)?",
    flags=re.IGNORECASE,
)
_PL_NEXT_YEAR_HINTS = (
    "przyszłego roku",
    "przyszlego roku",
    "przyszłym roku",
    "przyszlym roku",
    "przyszły rok",
    "przyszly rok",
)


def _sanitize_invented_years(
    content: str,
    deadline: str | None,
    source_text: str,
) -> tuple[str, str | None]:
    """Strip or rewrite LLM-invented calendar years (20xx) absent from ``source_text``."""
    source_years = set(_CALENDAR_YEAR_RE.findall(source_text))
    source_lower = source_text.lower()

    clean_deadline = deadline
    if clean_deadline:
        deadline_years = _CALENDAR_YEAR_RE.findall(clean_deadline)
        if any(year not in source_years for year in deadline_years):
            clean_deadline = None

    def _replace_quarter_year(match: re.Match[str]) -> str:
        quarter = match.group(1)
        year = match.group(2)
        if year in source_years:
            return match.group(0)
        if any(hint in source_lower for hint in _PL_NEXT_YEAR_HINTS):
            return f"Q{quarter} przyszłego roku"
        if "next year" in source_lower:
            return f"Q{quarter} next year"
        return f"Q{quarter}"

    clean_content = _QUARTER_YEAR_RE.sub(_replace_quarter_year, content)
    return clean_content, clean_deadline


def _clear_conflicting_decision_deadline(content: str, deadline: str | None) -> str | None:
    """Drop a decision's ``deadline`` if it contradicts a month/quarter already in ``content``."""
    if not deadline:
        return None
    content_tags = _extract_month_quarter_tags(content)
    deadline_tags = _extract_month_quarter_tags(deadline)
    if content_tags and deadline_tags and not (content_tags & deadline_tags):
        return None
    return deadline


def _normalize_tags(tags: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for tag in tags:
        clean = tag.strip()
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            result.append(clean)
    return result


def build_deterministic_quote(
    codes: list[str],
    chunk_speakers: dict[str, tuple[str, str]],
    *,
    max_chars: int = 180,
) -> str:
    """Resolve a verbatim quote deterministically from the primary cited utterance."""
    for code in codes:
        entry = chunk_speakers.get(code)
        if not entry:
            continue
        text = entry[1].strip()
        if not text:
            continue
        if len(text) <= max_chars:
            return text
        cut = text[: max_chars - 1]
        last_space = cut.rfind(" ")
        if last_space >= int(max_chars * 0.6):
            cut = cut[:last_space]
        return f"{cut.rstrip(' ,;:-')}…"
    return ""


def infer_glossary_topic_tags(
    content: str,
    glossary: list[GlossaryTerm],
    *,
    max_tags: int = 3,
) -> list[str]:
    """Deterministically attach matching glossary terms as lightweight topic tags."""
    if not content or not glossary:
        return []
    matched: list[str] = []
    for item in glossary:
        term = item.term.strip()
        if not term:
            continue
        term_re = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", flags=re.IGNORECASE)
        expansion = item.expansion.strip()
        if term_re.search(content):
            matched.append(term)
        elif len(expansion) >= 4 and re.search(
            rf"(?<!\w){re.escape(expansion)}(?!\w)", content, flags=re.IGNORECASE
        ):
            matched.append(term)
        if len(matched) >= max_tags:
            break
    return _normalize_tags(matched)


def parse_chunk_speakers_and_texts(chunk_text: str) -> dict[str, tuple[str, str]]:
    """Parse ``[Uxxx] [HH:MM:SS] Speaker: text`` lines into ``code -> (speaker, text)``."""
    mapping: dict[str, tuple[str, str]] = {}
    for line in chunk_text.splitlines():
        match = _CHUNK_LINE_RE.match(line.strip())
        if match:
            code = match.group(1).upper()
            speaker = match.group(2).strip()
            body = match.group(3).strip()
            mapping[code] = (speaker, body)
    return mapping


def _extract_owner_from_text(text: str) -> str | None:
    stripped = text.strip()
    if not stripped:
        return None

    m_role = _OWNER_WITH_ROLE_RE.match(stripped)
    if m_role:
        candidate = m_role.group(1).strip()
        first_word = candidate.split()[0].lower()
        if first_word not in _NON_OWNER_STARTERS:
            return candidate

    m_verb = _OWNER_BEFORE_VERB_RE.match(stripped)
    if m_verb:
        candidate = m_verb.group(1).strip()
        first_word = candidate.split()[0].lower()
        if first_word not in _NON_OWNER_STARTERS:
            return candidate

    return None


def _extract_deadline_from_text(text: str) -> str | None:
    stripped = text.strip()
    if not stripped:
        return None
    for pattern in _DEADLINE_PATTERNS:
        match = pattern.search(stripped)
        if match:
            cleaned = match.group(0).strip(" ,.;:()[]")
            if cleaned:
                return cleaned
    return None


def _select_relevant_sentences(
    text: str,
    owner: str | None,
    content: str,
) -> str:
    """Scope multi-sentence recap utterances strictly to sentences matching owner/action."""
    stripped = text.strip()
    if not stripped:
        return ""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(stripped) if s.strip()]
    if len(sentences) <= 1:
        return stripped

    owner_stem = ""
    if owner:
        first_word = re.sub(r"\s*\([^)]*\)", "", owner).strip().lower().split()
        if first_word:
            w = first_word[0]
            owner_stem = w[:-2] + "k" if len(w) >= 5 and w.endswith("ek") else w[:4]

    content_stems = {
        tok[:4]
        for tok in _SIMPLE_TOKEN_RE.findall(content.lower())
        if tok not in _EXTRACT_STOPWORDS and (not owner_stem or not tok.startswith(owner_stem))
    }

    matched: list[str] = []
    for sent in sentences:
        sent_lower = sent.lower()
        sent_tokens = _SIMPLE_TOKEN_RE.findall(sent_lower)
        sent_stems = {tok[:4] for tok in sent_tokens if tok not in _EXTRACT_STOPWORDS}
        owner_hit = bool(
            owner_stem
            and any(
                tok.startswith(owner_stem)
                or (len(tok) >= 5 and tok.endswith("ek") and (tok[:-2] + "k") == owner_stem)
                for tok in sent_tokens
            )
        )
        overlap = len(content_stems & sent_stems)
        if owner_hit or overlap >= 2:
            matched.append(sent)

    return " ".join(matched)


def extract_action_owner_and_deadline(
    content: str,
    quote: str = "",
    *,
    speaker: str | None = None,
    utterance_text: str = "",
    known_owner: str | None = None,
) -> tuple[str | None, str | None]:
    """Conservatively infer missing action_item ``owner`` and ``deadline`` from text/quote."""
    owner: str | None = known_owner
    scoped_utt_no_owner = _select_relevant_sentences(utterance_text, None, content)
    if owner is None:
        for source in (content, quote, scoped_utt_no_owner):
            if not source:
                continue
            owner = _extract_owner_from_text(source)
            if owner:
                break

    if owner is None and speaker:
        clean_speaker = _normalize_optional_str(speaker)
        if clean_speaker and clean_speaker.lower() not in {"unknown", "nieznany", "speaker"}:
            check_first_person = f"{content} {scoped_utt_no_owner or quote}"
            if _FIRST_PERSON_COMMIT_RE.search(check_first_person):
                owner = clean_speaker

    deadline: str | None = _extract_deadline_from_text(content)
    if deadline is None:
        scoped_quote = _select_relevant_sentences(quote, owner, content)
        scoped_utt = _select_relevant_sentences(utterance_text, owner, content)
        for source in (scoped_quote, scoped_utt):
            if not source:
                continue
            deadline = _extract_deadline_from_text(source)
            if deadline:
                break

    return owner, deadline


def postprocess_raw_fact(
    raw: RawExtractedFact,
    *,
    chunk: Chunk,
    idx: int,
    valid_codes: set[str],
    chunk_speakers: dict[str, tuple[str, str]],
    glossary: list[GlossaryTerm],
    scope: str = "base",
    role_hash: str | None = None,
    id_prefix: str = "fact",
) -> ExtractedFact | None:
    """Validate, clean, and ground a single ``RawExtractedFact`` across all cited codes."""
    raw_content = raw.content.strip()
    if not raw_content:
        return None
    codes = sanitize_utterance_codes(raw.utterance_codes, valid_codes)
    if not codes:
        return None

    cited_entries = [chunk_speakers[c] for c in codes if c in chunk_speakers]
    combined_utt_text = " ".join(text for _, text in cited_entries if text)
    quote = build_deterministic_quote(codes, chunk_speakers)
    content = _expand_terse_fragment(raw_content, quote, utterance_text=combined_utt_text)

    if raw.fact_type == "metric" and _has_ungrounded_metric_number(content, chunk.text):
        # Drop hallucinated metric figures not grounded anywhere in the source chunk.
        return None
    if raw.fact_type == "decision":
        content = _strip_decision_prefix(content)

    owner = _normalize_optional_str(raw.owner)
    deadline = _normalize_optional_str(raw.deadline)
    cited_source_text = combined_utt_text or chunk.text
    content, deadline = _sanitize_invented_years(content, deadline, cited_source_text)
    if raw.fact_type == "decision":
        deadline = _clear_conflicting_decision_deadline(content, deadline)

    if raw.fact_type == "action_item" and (owner is None or deadline is None):
        unique_speakers = list(dict.fromkeys(sp for sp, _ in cited_entries if sp))
        single_speaker = unique_speakers[0] if len(unique_speakers) == 1 else None
        inferred_owner, inferred_deadline = extract_action_owner_and_deadline(
            content,
            quote,
            speaker=single_speaker,
            utterance_text=combined_utt_text,
            known_owner=owner,
        )
        owner = owner or inferred_owner
        if deadline is None and inferred_deadline is not None:
            _, inferred_deadline = _sanitize_invented_years(
                "", inferred_deadline, cited_source_text
            )
            deadline = inferred_deadline

        # When multiple utterances/speakers are cited (e.g. Q+A pair), inspect each
        # cited entry individually so a 1st-person commitment in codes[1..] still resolves.
        if (owner is None or deadline is None) and len(cited_entries) > 1:
            for sp, txt in cited_entries:
                entry_owner, entry_deadline = extract_action_owner_and_deadline(
                    content,
                    "",
                    speaker=sp,
                    utterance_text=txt,
                    known_owner=owner,
                )
                if owner is None and entry_owner is not None:
                    owner = entry_owner
                if deadline is None and entry_deadline is not None:
                    _, entry_deadline = _sanitize_invented_years(
                        "", entry_deadline, cited_source_text
                    )
                    if entry_deadline is not None:
                        deadline = entry_deadline
                if owner is not None and deadline is not None:
                    break

    content = _clean_first_person_phrasing(content)
    importance = max(0.0, min(1.0, float(raw.base_global_importance)))
    return ExtractedFact(
        id=f"{id_prefix}-c{chunk.chunk_index}-{idx:02d}-{uuid.uuid4().hex[:8]}",
        scope=scope,  # type: ignore[arg-type]
        role_hash=role_hash,
        fact_type=raw.fact_type,
        content=content,
        owner=owner,
        deadline=deadline,
        topic_tags=infer_glossary_topic_tags(content, glossary),
        utterance_codes=codes,
        quote=quote,
        base_global_importance=importance,
    )


def _expand_terse_fragment(content: str, quote: str, utterance_text: str = "") -> str:
    """Replace bare metric/date fragments (<=6 words) with full grounded sentence context."""
    clean_content = content.strip()
    if not clean_content:
        return clean_content
    content_words = len(clean_content.split())
    if content_words > 6:
        return clean_content
    if content_words >= 5 and len(clean_content) > 45:
        return clean_content

    needle = clean_content.strip(".,:;!?\"'()[] ").lower()
    if not needle:
        return clean_content

    fact_nums, _ = _extract_scaled_numbers(clean_content)

    for candidate in (utterance_text.strip(), quote.strip()):
        if not candidate:
            continue
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(candidate) if s.strip()]
        # 1) Prefer sentence-level match (substring or matching numeric signature)
        for idx, sent in enumerate(sentences):
            sent_lower = sent.lower()
            sent_nums, _ = _extract_scaled_numbers(sent)
            has_match = needle in sent_lower or bool(fact_nums and (fact_nums & sent_nums))
            if not has_match:
                continue
            expanded = sent
            if (
                len(expanded) < 70
                and idx > 0
                and len(sentences[idx - 1]) + len(expanded) + 1 <= 280
            ):
                expanded = f"{sentences[idx - 1]} {expanded}"
            elif (
                len(expanded) < 70
                and idx + 1 < len(sentences)
                and len(expanded) + len(sentences[idx + 1]) + 1 <= 280
            ):
                expanded = f"{expanded} {sentences[idx + 1]}"
            if len(expanded.split()) >= max(5, content_words + 3) and len(expanded) <= 280:
                return expanded

        # 2) Fallback to full candidate if compact enough
        cand_words = len(candidate.split())
        cand_nums, _ = _extract_scaled_numbers(candidate)
        if (
            cand_words >= max(5, content_words + 3)
            and len(candidate) <= 280
            and (needle in candidate.lower() or bool(fact_nums and (fact_nums & cand_nums)))
        ):
            return candidate
    return clean_content


def _format_code_range(utterance_codes: list[str]) -> str:
    if not utterance_codes:
        return ""
    if len(utterance_codes) == 1:
        return utterance_codes[0]
    return f"{utterance_codes[0]}..{utterance_codes[-1]}"


async def extract_chunk_facts(
    chunk: Chunk,
    glossary: list[GlossaryTerm],
    llm: LLMClient,
    model: str,
    num_ctx: int = 4096,
    num_gpu: int | None = None,
    num_thread: int | None = None,
    think: bool | None = None,
) -> list[ExtractedFact]:
    """Extract role-agnostic structured facts from a single transcript chunk."""
    if not chunk.text.strip() or not chunk.utterance_codes:
        return []

    valid_codes = {code.upper() for code in chunk.utterance_codes}
    codes_preview = _format_code_range(chunk.utterance_codes)
    chunk_speakers = parse_chunk_speakers_and_texts(chunk.text)
    glossary_block = format_glossary_for_prompt(glossary)

    system_prompt = (
        "You are a precision meeting fact extractor.\n"
        "Extract 8-12 rich, self-contained, consolidated facts from dense transcript chunks "
        "(fewer only if the chunk is short or sparse; never exceed 15 facts) regardless of any "
        "specific job role (the transcript may be Polish, English, or mixed Ponglish).\n"
        "Fact types:\n"
        "- `decision`: ONLY agreed or approved team decisions, release commitments, scope cuts "
        "or deferrals/out-of-scope rulings (e.g. freezing a feature, postponing a DB upgrade or "
        "compliance work to a later quarter), frontend/backend scope allocations, approved process "
        "rules (e.g. bug-triage rotation), or approved budget/negotiation stances (e.g. approved "
        "contractor/cloud budget or SLA ceiling). Do NOT classify raw client requirements, "
        "contract values, competitor offers, or risk warnings as `decision`. Do NOT prefix "
        "'Decyzja:' or 'Decision:'. Only set `deadline` if that exact decision has a deadline "
        "matching its text.\n"
        "- `action_item`: concrete task assigned to an owner. For EVERY `action_item`, ALWAYS "
        "populate `owner` (person, role, or team — including the speaking person when they commit "
        "in first person such as 'Wyślę...' / 'Biorę na siebie...' / 'I will...') and `deadline` "
        "(ONLY the deadline belonging specifically to that person's task, never another person's "
        "deadline from the same summary utterance); set JSON null ONLY when genuinely absent "
        "(NEVER write 'nieokreślony', 'brak terminu', 'unknown', or 'TBD').\n"
        "- `risk`: genuine business, delivery, staffing, legal, security, SLA, commercial, or "
        "technical risks, production incidents/outages, external dependencies, blockers, critical "
        "bugs, or competitive threats (prefer `metric` or `discussion_point` for neutral effort "
        "estimations or routine feature requests that do not pose a threat).\n"
        "- `open_question`: unresolved question needing follow-up or future decision.\n"
        "- `metric`: concrete business, product, or technical numbers/KPIs (revenue/MRR, contract "
        "and upsell values, competitor price gaps, churn %, SLA %, latency/req/s, UX drop-off %, "
        "velocity/story points, effort estimations, support ticket counts, cloud/contractor costs, "
        "marketing spend/CAC/CPL, hiring pipeline/salary band %). NEVER invent or compute numbers "
        "not explicitly stated in the transcript!\n"
        "- `discussion_point`: substantive technical, architectural, product, staffing, effort "
        "estimation, client requirement, competitive positioning, or negotiation point.\n"
        "Strict rules:\n"
        "- CONSOLIDATE related same-topic figures from the same exchange into ONE rich fact "
        "instead of emitting 3-4 tiny fragmented micro-metrics (e.g. combine MRR growth + "
        "clients into one fact; combine load req/s + latency ms into one fact; combine recruiting "
        "pipeline + salary band increase into one fact; combine campaign leads + demos + CPL into "
        "one fact).\n"
        "- Capture ALL agreed decisions (including scope cuts/deferrals, frontend/backend scope "
        "allocations, approved process rules, and budget/SLA approvals), ALL concrete business "
        "and technical metrics with exact verbatim numbers, ALL action items, ALL major risks, "
        "and key competitive/negotiation points.\n"
        "- PRESERVE exact meaning faithfully — NEVER invert, distort, or fabricate claims (e.g. "
        "never invert a staffing departure/shortage into a 'hiring freeze', and never turn a "
        "client's demand into an agreed team decision).\n"
        "- ALWAYS write every `content` in grammatically correct, neutral 3rd-person or Polish "
        "infinitive form (e.g. 'Trzech kandydatów na etapie technicznym...', 'Kasia wyśle...'). "
        "NEVER write 1st-person speech ('Biorę na siebie...', 'Wyślę...', 'wysyła mi...') and "
        "NEVER copy raw dialog questions ('Marek, wpiszesz to do sprintu?').\n"
        "- Every `content` MUST be a complete, self-contained sentence with clear subject and "
        "context — NEVER emit bare fragments like '320 tysięcy złotych rocznie' or '850 zapytań "
        "na sekundę' without naming what client, contract, or system it refers to.\n"
        "- IMPORTANT: Match the transcript's language verbatim — if the transcript is in Polish, "
        "write every `content` and `deadline` in Polish (do NOT translate to English).\n"
        "- NEVER invent calendar years (like 2023, 2024, 2025) or ISO dates (YYYY-MM-DD) that do "
        "NOT appear verbatim in the transcript; keep relative dates verbatim (e.g. 'Q1 przyszłego "
        "roku', 'dziś', 'jutro', 'do piątku').\n"
        "- Cite ONLY utterance codes that appear verbatim in this chunk. When a decision, risk, "
        "action item, or metric relies on the topic, entity, or numbers from the immediately "
        "preceding question/turn, cite BOTH Q+A utterance codes (e.g. [\"U010\", \"U011\"]).\n"
        "- Rate `base_global_importance` in [0.0, 1.0]: decisions/critical actions ~0.85-0.95, "
        "major risks & key business/technical metrics ~0.75-0.90, minor individual logistics "
        "(e.g. a single person's temporary weekend laptop/travel availability) ~0.35-0.45.\n"
        "- Return compact JSON matching the schema strictly."
    )

    # Static glossary precedes dynamic chunk header so Ollama reuses the KV-cache prefix.
    user_prompt = (
        f"Domain glossary:\n{glossary_block}\n\n"
        f"Chunk #{chunk.chunk_index} | Valid utterance codes: [{codes_preview}]\n\n"
        f"Transcript chunk:\n{chunk.text}"
    )

    response = await invoke_chat_json(
        llm,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        ChunkExtractionResponse,
        temperature=0.05,
        num_ctx=num_ctx,
        num_gpu=num_gpu,
        num_thread=num_thread,
        model=model,
        think=think,
    )

    extracted: list[ExtractedFact] = []
    for idx, raw in enumerate(response.facts):
        fact = postprocess_raw_fact(
            raw,
            chunk=chunk,
            idx=idx,
            valid_codes=valid_codes,
            chunk_speakers=chunk_speakers,
            glossary=glossary,
            scope="base",
            role_hash=None,
            id_prefix="fact",
        )
        if fact is not None:
            extracted.append(fact)
    return extracted


async def extract_meeting_facts(
    chunks: list[Chunk],
    glossary: list[GlossaryTerm],
    llm: LLMClient,
    model: str,
    num_ctx: int = 4096,
    num_gpu: int | None = None,
    num_thread: int | None = None,
    think: bool | None = None,
    on_progress: Callable[[int, int], Awaitable[None]] | None = None,
) -> list[ExtractedFact]:
    """Run sequential Map extraction across all chunks to stay VRAM-safe across all tiers."""
    total = len(chunks)
    if total == 0:
        return []

    all_facts: list[ExtractedFact] = []
    for idx, chunk in enumerate(chunks, start=1):
        chunk_facts = await extract_chunk_facts(
            chunk=chunk,
            glossary=glossary,
            llm=llm,
            model=model,
            num_ctx=num_ctx,
            num_gpu=num_gpu,
            num_thread=num_thread,
            think=think,
        )
        all_facts.extend(chunk_facts)
        if on_progress is not None:
            await on_progress(idx, total)

    return all_facts
