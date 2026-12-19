"""Stage 3 (Map): Role-agnostic structured fact extraction per transcript chunk."""

from __future__ import annotations

import re
import uuid
from collections.abc import Awaitable, Callable

from pydantic import BaseModel, Field

from backend.app.llm.client import LLMClient
from backend.app.models.schemas import Chunk, ExtractedFact, FactType, GlossaryTerm

_CODE_CLEAN_RE = re.compile(r"U\d{3,4}", flags=re.IGNORECASE)


class RawExtractedFact(BaseModel):
    """Schema requested from the LLM during per-chunk structured extraction.

    Core grounding fields (``utterance_codes``, ``quote``, ``topic_tags``,
    ``base_global_importance``) are intentionally required (no default) so Ollama's
    JSON-schema grammar sampler always forces small local models (e.g. Qwen3 4B) to
    emit them instead of taking a shorter grammar path.
    """

    fact_type: FactType
    content: str = Field(min_length=1)
    utterance_codes: list[str] = Field(min_length=1)
    quote: str
    topic_tags: list[str]
    owner: str | None = None
    deadline: str | None = None
    base_global_importance: float = Field(ge=0.0, le=1.0)


class ChunkExtractionResponse(BaseModel):
    """Structured JSON envelope returned by the LLM for a single chunk."""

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


async def extract_chunk_facts(
    chunk: Chunk,
    glossary: list[GlossaryTerm],
    llm: LLMClient,
    model: str,
    num_ctx: int = 4096,
) -> list[ExtractedFact]:
    """Extract role-agnostic structured facts from a single transcript chunk."""
    if not chunk.text.strip() or not chunk.utterance_codes:
        return []

    valid_codes = {code.upper() for code in chunk.utterance_codes}
    codes_preview = ", ".join(chunk.utterance_codes)

    system_prompt = (
        "You are a precision meeting fact extractor.\n"
        "Extract ALL concrete, grounded facts from the provided transcript chunk regardless of "
        "any specific job role (the transcript may be Polish, English, or mixed Ponglish).\n"
        "Fact types:\n"
        "- `decision`: agreed decision or commitment.\n"
        "- `action_item`: concrete task assigned to an owner (fill `owner` and `deadline` ONLY "
        "when explicitly stated).\n"
        "- `risk`: risk, blocker, SLA/security/delivery concern, or external dependency.\n"
        "- `open_question`: unresolved question needing follow-up or future decision.\n"
        "- `metric`: concrete budget, KPI, timeline date, headcount, or quantitative figure.\n"
        "- `discussion_point`: substantive technical, product, staffing, or client topic.\n"
        "Strict rules:\n"
        "- Write each fact clearly in the main language of the transcript.\n"
        "- Cite ONLY utterance codes that appear verbatim in this chunk.\n"
        "- Include a short verbatim `quote` from the cited utterance.\n"
        "- Rate `base_global_importance` in [0.0, 1.0] (decisions/critical actions ~0.85-0.95, "
        "major risks ~0.75-0.90, side details ~0.3-0.55).\n"
        "- Return JSON matching the schema strictly."
    )

    user_prompt = (
        f"Chunk #{chunk.chunk_index} | Valid utterance codes: [{codes_preview}]\n\n"
        f"Domain glossary:\n{format_glossary_for_prompt(glossary)}\n\n"
        f"Transcript chunk:\n{chunk.text}"
    )

    response = await llm.chat_json(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        ChunkExtractionResponse,
        temperature=0.05,
        num_ctx=num_ctx,
        model=model,
    )

    extracted: list[ExtractedFact] = []
    for idx, raw in enumerate(response.facts):
        content = raw.content.strip()
        if not content:
            continue
        codes = sanitize_utterance_codes(raw.utterance_codes, valid_codes)
        if not codes:
            # Reject ungrounded facts whose cited utterance codes do not exist in this chunk.
            continue
        importance = max(0.0, min(1.0, float(raw.base_global_importance)))
        extracted.append(
            ExtractedFact(
                id=f"fact-c{chunk.chunk_index}-{idx:02d}-{uuid.uuid4().hex[:8]}",
                scope="base",
                role_hash=None,
                fact_type=raw.fact_type,
                content=content,
                owner=_normalize_optional_str(raw.owner),
                deadline=_normalize_optional_str(raw.deadline),
                topic_tags=_normalize_tags(raw.topic_tags),
                utterance_codes=codes,
                quote=raw.quote.strip(),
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
    on_progress: Callable[[int, int], Awaitable[None]] | None = None,
) -> list[ExtractedFact]:
    """Run sequential Map extraction across all chunks to stay VRAM-safe on 4 GB GPUs."""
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
        )
        all_facts.extend(chunk_facts)
        if on_progress is not None:
            await on_progress(idx, total)

    return all_facts
