"""Stage 1 Baseline: Single-prompt role-personalized meeting minutes generator."""

from __future__ import annotations

import re
from typing import Literal

from backend.app.config import Settings, get_settings
from backend.app.llm.client import _UNSET, LLMClient, _UnsetType, invoke_chat_json
from backend.app.models.schemas import (
    DetectedLanguage,
    GlossaryTerm,
    MinutesDocument,
    PipelineConfig,
    RoleProfile,
    Utterance,
)

from .chunker import estimate_tokens, format_utterance_line

_PL_DIACRITICS_RE = re.compile(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]")
_PL_STOPWORDS = frozenset(
    {
        "nie",
        "tak",
        "jest",
        "oraz",
        "ale",
        "dla",
        "przez",
        "będzie",
        "mamy",
        "trzeba",
        "możemy",
        "żeby",
        "który",
        "która",
        "które",
        "spotkanie",
        "ustaliliśmy",
    }
)
_EN_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "that",
        "with",
        "this",
        "from",
        "have",
        "will",
        "would",
        "should",
        "meeting",
        "decision",
        "action",
    }
)


def resolve_output_language(
    requested: Literal["auto", "pl", "en"],
    utterances: list[Utterance],
) -> Literal["pl", "en"]:
    """Resolve ``auto`` output language from utterances (mixed/Ponglish defaults to ``pl``)."""
    if requested in ("pl", "en"):
        return requested
    sample = " ".join(u.text for u in utterances[:40])
    if not sample.strip():
        return "pl"
    if len(_PL_DIACRITICS_RE.findall(sample)) >= 3:
        return "pl"
    words = re.findall(r"[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]+", sample.lower())
    pl_hits = sum(1 for w in words if w in _PL_STOPWORDS)
    en_hits = sum(1 for w in words if w in _EN_STOPWORDS)
    if en_hits > pl_hits * 2 and en_hits >= 4:
        return "en"
    return "pl"


def _format_glossary_block(glossary: list[GlossaryTerm]) -> str:
    if not glossary:
        return "None."
    lines = []
    for item in glossary:
        extra = f" ({item.notes})" if item.notes else ""
        lines.append(f"- {item.term}: {item.expansion}{extra}")
    return "\n".join(lines)


def _truncate_transcript_for_ctx(
    utterances: list[Utterance],
    max_tokens: int,
) -> tuple[str, bool]:
    """Build transcript text truncated safely on utterance boundaries to fit ``max_tokens``."""
    lines: list[str] = []
    used = 0
    truncated = False
    for utt in utterances:
        line = format_utterance_line(utt)
        tok = estimate_tokens(line)
        if lines and used + tok > max_tokens:
            truncated = True
            break
        lines.append(line)
        used += tok
    text = "\n".join(lines)
    if truncated:
        text += "\n[... transcript truncated to fit single-prompt baseline context window ...]"
    return text, truncated


async def run_baseline_minutes(
    utterances: list[Utterance],
    meeting_title: str,
    role: RoleProfile,
    glossary: list[GlossaryTerm],
    config: PipelineConfig,
    llm: LLMClient,
    *,
    settings: Settings | None = None,
    num_ctx: int | None = None,
    num_gpu: int | None | _UnsetType = _UNSET,
    num_thread: int | None = None,
    think: bool | None = None,
    detected_language: DetectedLanguage | None = None,
) -> MinutesDocument:
    """Generate a full ``MinutesDocument`` in a single LLM prompt (baseline for evaluation)."""
    resolved_settings = settings or get_settings()
    model_name, default_ctx, disable_thinking = resolved_settings.resolve_model(
        config.model_profile,
        config.model_name,
    )
    effective_ctx = num_ctx if num_ctx is not None else default_ctx
    effective_think = think if think is not None else (False if disable_thinking else None)
    if config.output_language in ("pl", "en"):
        output_lang: Literal["pl", "en"] = config.output_language
    elif detected_language is not None:
        output_lang = "en" if detected_language == "en" else "pl"
    else:
        output_lang = resolve_output_language(config.output_language, utterances)
    lang_label = "Polish (pl)" if output_lang == "pl" else "English (en)"

    # Reserve ~35% of context window for instructions, glossary, and structured JSON output.
    max_transcript_tokens = max(512, int(effective_ctx * 0.62))
    transcript_text, _ = _truncate_transcript_for_ctx(utterances, max_transcript_tokens)

    system_prompt = (
        "You are an expert meeting minutes assistant operating strictly offline.\n"
        f"Generate a single structured JSON MinutesDocument written strictly in {lang_label}.\n"
        "Rules:\n"
        "- Never invent facts, owners, dates, or utterance codes.\n"
        "- Never echo prompt instructions, field descriptions, schema hints, or placeholder "
        "templates into any JSON field.\n"
        "- Every bullet must be a complete, self-contained statement (never a bare date or "
        "bare number without context) and MUST include exact `utterance_codes` (e.g. [\"U001\"]) "
        "taken from the transcript.\n"
        "- For every action item, populate `owner` and `deadline` whenever stated in the "
        "transcript (null only when absent).\n"
        "- Keep global critical decisions and action items even while personalizing `for_you` "
        "for the target role.\n"
        "- Respect the target role's `detail_level` and `max_bullets` budget."
    )

    user_prompt = (
        f"Meeting title: {meeting_title}\n"
        f"Output language: {lang_label} (set `output_language` to \"{output_lang}\")\n"
        f"Target role: {role.name}\n"
        f"Focus topics: {', '.join(role.focus_topics)}\n"
        f"Deprioritize: {', '.join(role.deprioritize) or 'None'}\n"
        f"Always include fact types: {', '.join(role.always_include)}\n"
        f"Detail level: {role.detail_level} | Max bullets: {role.max_bullets}\n\n"
        f"Domain glossary:\n{_format_glossary_block(glossary)}\n\n"
        f"Transcript:\n{transcript_text}"
    )

    doc = await invoke_chat_json(
        llm,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        MinutesDocument,
        temperature=0.2,
        num_ctx=effective_ctx,
        num_gpu=num_gpu,
        num_thread=num_thread,
        model=model_name,
        think=effective_think,
    )

    # Ensure top-level document metadata matches the requested meeting, role, and language.
    return doc.model_copy(
        update={
            "meeting_title": meeting_title,
            "role_name": role.name,
            "output_language": output_lang,
        }
    )
