"""Stage 2: Utterance-aligned transcript chunking with overlap."""

from __future__ import annotations

import math

from backend.app.models.schemas import Chunk, Utterance


def format_timestamp(seconds: float | None) -> str:
    """Format seconds into ``HH:MM:SS`` for compact prompt anchors."""
    if seconds is None or seconds < 0:
        return ""
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_utterance_line(utterance: Utterance) -> str:
    """Render a single utterance with its ``[Uxxx]`` anchor, optional timestamp, and speaker."""
    ts = format_timestamp(utterance.start_sec)
    if ts:
        return f"[{utterance.utterance_code}] [{ts}] {utterance.speaker}: {utterance.text}"
    return f"[{utterance.utterance_code}] {utterance.speaker}: {utterance.text}"


def estimate_tokens(text: str) -> int:
    """Deterministic offline token estimate tuned for Polish, English, and Ponglish text."""
    stripped = text.strip()
    if not stripped:
        return 0
    # Blended char/word estimate: Polish morphology averages ~3.6 chars/token; English ~4.0.
    char_est = len(stripped) / 3.7
    word_est = len(stripped.split()) * 1.35
    return max(1, math.ceil(max(char_est, word_est)))


def effective_chunk_target_tokens(requested_target: int, num_ctx: int) -> int:
    """Cap chunk size so prompt + chunk + structured JSON output fit safely in ``num_ctx``."""
    if requested_target <= 0:
        raise ValueError("requested_target must be positive")
    if num_ctx <= 0:
        return requested_target
    if num_ctx <= 4096:
        return min(requested_target, 1100)
    return min(requested_target, max(1100, int(num_ctx * 0.30)))


def chunk_utterances(
    utterances: list[Utterance],
    target_tokens: int = 1800,
    overlap_utterances: int = 2,
) -> list[Chunk]:
    """Split utterances into overlapping chunks strictly along utterance boundaries.

    Guarantees:
    - Never splits an individual utterance in half.
    - A single utterance larger than ``target_tokens`` becomes its own 1-utterance chunk.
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
