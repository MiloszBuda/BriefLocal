"""Stage 3 (Map): Role-agnostic structured fact extraction per transcript chunk."""

from __future__ import annotations

import re
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from backend.app.llm.client import LLMClient, invoke_chat_json
from backend.app.models.schemas import Chunk, ExtractedFact, FactType, GlossaryTerm

_CODE_CLEAN_RE = re.compile(r"U\d{3,4}", flags=re.IGNORECASE)
_CHUNK_LINE_RE = re.compile(
    r"^\[(U\d{3,4})\]\s*(?:\[\d{2}:\d{2}:\d{2}\]\s*)?([^:\n]{1,80}?)\s*:\s*(.+)$",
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
    r"\b(?:wyślę|prześlę|przygotuję|ustalę|wdrożę|włączę|dodam|zaktualizuję|"
    r"sprawdzę|zweryfikuję|dostarczę|zorganizuję|napiszę|opracuję|utworzę|"
    r"skonfiguruję|przetestuję|naprawię|zrobię|ogarnę|zajmę\s+się|przekażę|"
    r"muszę|potrzebuję|wezmę|"
    r"i\s+will|i'll|i\s+need\s+to|i\s+have\s+to|i'm\s+going\s+to|i\s+am\s+going\s+to)\b",
    flags=re.IGNORECASE,
)

_PL_WEEKDAYS = (
    r"poniedziałku|poniedziałkiem|wtorku|wtorkiem|środy|srody|środą|"
    r"czwartku|czwartkiem|piątku|piatku|piątkiem|piatkiem|"
    r"soboty|sobotą|niedzieli|niedzielą|weekendu|weekendem"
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
    # Polish: "do jutra do 12:00", "do jutra", "na jutro", "do dziś do 16:00"
    re.compile(
        r"\b(?:do|przed|na)\s+(?:jutra|jutro|dzisiaj|dziś|dzis)"
        r"(?:\s+(?:do\s+)?(?:godz\.?\s*)?\d{1,2}(?::\d{2})?)?\b",
        flags=re.IGNORECASE,
    ),
    # Polish: "do czwartku 10 października", "przed piątkiem", "do poniedziałku do 15:00"
    re.compile(
        rf"\b(?:do|przed|na)\s+(?:{_PL_WEEKDAYS})"
        rf"(?:,?\s+\d{{1,2}}\s+(?:{_PL_MONTHS})(?:\s+\d{{4}})?|"
        r",?\s+\d{1,2}[./-]\d{1,2}(?:[./-]\d{2,4})?)?"
        r"(?:\s+(?:do\s+)?(?:godz\.?\s*)?\d{1,2}:\d{2})?\b",
        flags=re.IGNORECASE,
    ),
    # Polish: "do końca tygodnia / dnia / miesiąca / sprintu / Q3"
    re.compile(
        r"\b(?:do|przed|na)\s+końca\s+(?:dnia|tygodnia|miesiąca|miesiaca|kwartału|kwartalu|roku|sprintu|Q[1-4])\b",
        flags=re.IGNORECASE,
    ),
    # Polish: "do 15 października", "na 10.10", "do 2025-10-15", "do 12:00", "do Q4"
    re.compile(
        rf"\b(?:do|przed|na)\s+(?:\d{{1,2}}\s+(?:{_PL_MONTHS})(?:\s+\d{{4}})?|"
        r"\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?|"
        r"(?:godz\.?\s*)?\d{1,2}:\d{2}|Q[1-4](?:\s+\d{4})?)\b",
        flags=re.IGNORECASE,
    ),
    # Polish duration deadline: "w ciągu 2 dni"
    re.compile(
        r"\bw\s+ciągu\s+\d+\s+(?:dni|dnia|godzin|tygodni)\b",
        flags=re.IGNORECASE,
    ),
    # English: "by Friday at 5pm", "by tomorrow 12:00", "before Monday", "by Oct 15", "by EOD"
    re.compile(
        r"\b(?:by|before|until|due)\s+(?:"
        r"tomorrow|today|EOD|EOW|end\s+of\s+(?:day|week|month|quarter|sprint|Q[1-4])|"
        rf"(?:{_EN_WEEKDAYS})(?:,?\s+(?:(?:{_EN_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?|"
        rf"\d{{1,2}}\s+(?:{_EN_MONTHS})))?|"
        rf"(?:{_EN_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?|"
        rf"\d{{1,2}}\s+(?:{_EN_MONTHS})|"
        r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}(?:/\d{2,4})?"
        r")(?:\s+(?:at\s+)?\d{1,2}(?::\d{2})?\s*(?:am|pm)?)?\b",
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


def _normalize_optional_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped or stripped.lower() in {"none", "null", "n/a", "brak", "-"}:
        return None
    return stripped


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


def extract_action_owner_and_deadline(
    content: str,
    quote: str = "",
    *,
    speaker: str | None = None,
    utterance_text: str = "",
) -> tuple[str | None, str | None]:
    """Conservatively infer missing action_item ``owner`` and ``deadline`` from text/quote."""
    owner: str | None = None
    for source in (content, quote):
        owner = _extract_owner_from_text(source)
        if owner:
            break

    if owner is None and speaker:
        clean_speaker = _normalize_optional_str(speaker)
        if clean_speaker and clean_speaker.lower() not in {"unknown", "nieznany", "speaker"}:
            check_first_person = f"{quote} {utterance_text} {content}"
            if _FIRST_PERSON_COMMIT_RE.search(check_first_person):
                owner = clean_speaker

    deadline: str | None = None
    for source in (content, quote, utterance_text):
        deadline = _extract_deadline_from_text(source)
        if deadline:
            break

    return owner, deadline


def _expand_terse_fragment(content: str, quote: str, utterance_text: str = "") -> str:
    """Replace bare 1-4 word fragments (e.g. '15 października', '180 tys. PLN') with context."""
    clean_content = content.strip()
    if not clean_content:
        return clean_content
    content_words = len(clean_content.split())
    if content_words > 4:
        return clean_content

    needle = clean_content.strip(".,:;!?\"'()[] ").lower()
    if not needle:
        return clean_content

    for candidate in (utterance_text.strip(), quote.strip()):
        if not candidate:
            continue
        cand_words = len(candidate.split())
        if (
            cand_words >= max(5, content_words + 3)
            and len(candidate) <= 220
            and needle in candidate.lower()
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
        "Extract the 5-8 highest-signal, concrete, grounded facts from the provided transcript "
        "chunk regardless of any specific job role (the transcript may be Polish, English, or "
        "mixed Ponglish).\n"
        "Fact types:\n"
        "- `decision`: agreed decision or commitment.\n"
        "- `action_item`: concrete task assigned to an owner. For EVERY `action_item`, ALWAYS "
        "populate `owner` (person, role, or team — including the speaking person when they commit "
        "in first person such as 'Wyślę...' / 'I will...') and `deadline` (exact due date/time "
        "such as 'do jutra do 12:00' or 'do czwartku 10 października') whenever stated; set null "
        "ONLY when genuinely absent.\n"
        "- `risk`: risk, blocker, SLA/security/delivery concern, or external dependency.\n"
        "- `open_question`: unresolved question needing follow-up or future decision.\n"
        "- `metric`: concrete budget, KPI, timeline date, headcount, or quantitative figure.\n"
        "- `discussion_point`: substantive technical, product, staffing, or client topic.\n"
        "Strict rules:\n"
        "- Consolidate related details from the same utterance or exchange into ONE concise fact "
        "(target 5-8 facts total for this chunk; NEVER exceed 10 facts). Prioritize decisions, "
        "action items, risks, open questions, and key metrics; avoid redundant low-value "
        "`discussion_point` fluff.\n"
        "- Every `content` MUST be a complete, concise, self-contained statement with clear "
        "subject and context — NEVER emit a bare date (e.g. '15 października'), bare number "
        "(e.g. '800 req/s'), or bare currency amount (e.g. '180 tys. PLN') without explaining "
        "what it refers to.\n"
        "- IMPORTANT: Match the transcript's language verbatim — if the transcript is in Polish, "
        "write every `content` and `deadline` in Polish (do NOT translate to English).\n"
        "- Cite ONLY utterance codes that appear verbatim in this chunk.\n"
        "- Rate `base_global_importance` in [0.0, 1.0] (decisions/critical actions ~0.85-0.95, "
        "major risks ~0.75-0.90, side details ~0.3-0.55).\n"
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
    )

    extracted: list[ExtractedFact] = []
    for idx, raw in enumerate(response.facts):
        raw_content = raw.content.strip()
        if not raw_content:
            continue
        codes = sanitize_utterance_codes(raw.utterance_codes, valid_codes)
        if not codes:
            # Reject ungrounded facts whose cited utterance codes do not exist in this chunk.
            continue
        primary_entry = chunk_speakers.get(codes[0])
        utt_text = primary_entry[1] if primary_entry else ""
        quote = build_deterministic_quote(codes, chunk_speakers)
        content = _expand_terse_fragment(raw_content, quote, utterance_text=utt_text)
        owner = _normalize_optional_str(raw.owner)
        deadline = _normalize_optional_str(raw.deadline)
        if raw.fact_type == "action_item" and (owner is None or deadline is None):
            speaker_name: str | None = (
                primary_entry[0] if len(codes) == 1 and primary_entry else None
            )
            inferred_owner, inferred_deadline = extract_action_owner_and_deadline(
                content,
                quote,
                speaker=speaker_name,
                utterance_text=utt_text,
            )
            owner = owner or inferred_owner
            deadline = deadline or inferred_deadline
        importance = max(0.0, min(1.0, float(raw.base_global_importance)))
        extracted.append(
            ExtractedFact(
                id=f"fact-c{chunk.chunk_index}-{idx:02d}-{uuid.uuid4().hex[:8]}",
                scope="base",
                role_hash=None,
                fact_type=raw.fact_type,
                content=content,
                owner=owner,
                deadline=deadline,
                topic_tags=infer_glossary_topic_tags(content, glossary),
                utterance_codes=codes,
                quote=quote,
                base_global_importance=importance,
            )
        )
    return extracted


async def extract_meeting_facts(
    chunks: list[Chunk],
    glossary: list[GlossaryTerm],
    llm: LLMClient,
    model: str,
    num_ctx: int = 4096,
    num_gpu: int | None = None,
    num_thread: int | None = None,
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
        )
        all_facts.extend(chunk_facts)
        if on_progress is not None:
            await on_progress(idx, total)

    return all_facts
