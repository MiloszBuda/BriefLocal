"""Stage 2: Utterance-aligned transcript chunking with overlap."""

from __future__ import annotations

import math
import re

from backend.app.models.schemas import Chunk, Utterance

_PL_DIACRITIC_RE = re.compile(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]")
_DIGIT_RE = re.compile(r"\d")
_PUNCT_RE = re.compile(r"[\[\]{}()<>:;,.!?/\\|@#$%^&*+=~`\"'-]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def format_timestamp(seconds: float | None) -> str:
    """Format seconds into ``HH:MM:SS`` for compact prompt anchors."""
    if seconds is None or seconds < 0:
        return ""
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_utterance_line(
    utterance: Utterance,
    *,
    include_timestamp: bool = False,
) -> str:
    """Render a single utterance with its ``[Uxxx]`` anchor, speaker, and optional timestamp."""
    if include_timestamp:
        ts = format_timestamp(utterance.start_sec)
        if ts:
            return f"[{utterance.utterance_code}] [{ts}] {utterance.speaker}: {utterance.text}"
    return f"[{utterance.utterance_code}] {utterance.speaker}: {utterance.text}"


def estimate_tokens(text: str) -> int:
    """Deterministic offline BPE-aware token estimate tuned for Polish, English, and Ponglish."""
    stripped = text.strip()
    if not stripped:
        return 0
    n_chars = len(stripped)
    n_words = len(stripped.split())
    n_diac = len(_PL_DIACRITIC_RE.findall(stripped))
    n_digits = len(_DIGIT_RE.findall(stripped))
    n_punct = len(_PUNCT_RE.findall(stripped))

    pl_ratio = min(1.0, (n_diac / n_chars) / 0.035)
    prose_chars = max(0, n_chars - n_digits - n_punct)
    chars_per_tok = 4.0 - 0.95 * pl_ratio
    char_est = (prose_chars / chars_per_tok) + (n_digits * 0.85) + (n_punct * 0.40)
    word_est = n_words * (1.35 + 0.65 * pl_ratio)
    return max(1, math.ceil(max(char_est, word_est)))


def effective_chunk_target_tokens(requested_target: int, num_ctx: int) -> int:
    """Cap chunk size so prompt + chunk + structured JSON output fit safely in ``num_ctx``."""
    if requested_target <= 0:
        raise ValueError("requested_target must be positive")
    if num_ctx <= 0:
        return requested_target
    if num_ctx <= 4096:
        return min(requested_target, 1350)
    return min(requested_target, max(1350, int(num_ctx * 0.30)))


def _split_oversized_utterance(utterance: Utterance, target_tokens: int) -> list[str]:
    """Sentence-split an oversized utterance into formatted slices fitting ``target_tokens``."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(utterance.text.strip()) if s.strip()]
    if len(sentences) <= 1:
        return [format_utterance_line(utterance)]

    prefix = f"[{utterance.utterance_code}] {utterance.speaker}: "
    slices: list[str] = []
    current_sents: list[str] = []

    for sent in sentences:
        candidate_text = " ".join([*current_sents, sent])
        candidate_line = f"{prefix}{candidate_text}"
        if current_sents and estimate_tokens(candidate_line) > target_tokens:
            slices.append(f"{prefix}{' '.join(current_sents)}")
            current_sents = [sent]
        else:
            current_sents.append(sent)

    if current_sents:
        slices.append(f"{prefix}{' '.join(current_sents)}")

    return slices


def chunk_utterances(
    utterances: list[Utterance],
    target_tokens: int = 1800,
    overlap_utterances: int = 1,
) -> list[Chunk]:
    """Split utterances into overlapping chunks along utterance boundaries.

    Guarantees:
    - Never splits normal utterances in half.
    - Any single oversized utterance exceeding ``target_tokens`` is sentence-split into
      bounded slices preserving its ``[Uxxx]`` anchor so a monologue cannot overflow ``num_ctx``.
    - Overlap strictly advances the start index so iteration always terminates.
    """
    if not utterances:
        return []
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    if overlap_utterances < 0:
        raise ValueError("overlap_utterances must be non-negative")

    formatted_lines = [format_utterance_line(utt) for utt in utterances]
    line_tokens = [estimate_tokens(line) for line in formatted_lines]

    chunks: list[Chunk] = []
    start_idx = 0
    n = len(utterances)

    while start_idx < n:
        end_idx = start_idx
        acc_tokens = 0

        while end_idx < n:
            next_tok = line_tokens[end_idx]
            if end_idx > start_idx and acc_tokens + next_tok > target_tokens:
                break
            acc_tokens += next_tok
            end_idx += 1

        chunk_utts = utterances[start_idx:end_idx]
        if len(chunk_utts) == 1 and line_tokens[start_idx] > target_tokens:
            for slice_text in _split_oversized_utterance(chunk_utts[0], target_tokens):
                chunks.append(
                    Chunk(
                        chunk_index=len(chunks),
                        utterance_codes=[chunk_utts[0].utterance_code],
                        text=slice_text,
                        token_estimate=estimate_tokens(slice_text),
                    )
                )
        else:
            chunk_text = "\n".join(formatted_lines[start_idx:end_idx])
            chunks.append(
                Chunk(
                    chunk_index=len(chunks),
                    utterance_codes=[u.utterance_code for u in chunk_utts],
                    text=chunk_text,
                    token_estimate=estimate_tokens(chunk_text),
                )
            )

        if end_idx >= n:
            break

        # Step back by at most (chunk_len - 1) so start_idx always strictly increases.
        chunk_len = end_idx - start_idx
        effective_overlap = min(overlap_utterances, max(0, chunk_len - 1))
        start_idx = end_idx - effective_overlap

    return chunks
