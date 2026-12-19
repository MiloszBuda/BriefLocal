"""Exporters for normalized meeting transcripts (plain TXT and WebVTT)."""

from __future__ import annotations

from collections.abc import Sequence

from backend.app.models.schemas import Utterance
from backend.app.parsers.normalizer import format_timestamp

_GENERIC_SPEAKERS = frozenset({"", "unknown", "mówca", "mowca", "speaker"})


def _is_named_speaker(speaker: str | None) -> bool:
    if not speaker:
        return False
    return speaker.strip().casefold() not in _GENERIC_SPEAKERS


def _format_vtt_timestamp(seconds: float) -> str:
    """Format seconds as WebVTT ``HH:MM:SS.mmm``."""
    total_ms = max(0, round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def export_transcript_txt(utterances: Sequence[Utterance]) -> str:
    """Export utterances as clean timestamped ``[HH:MM:SS] Speaker: text`` lines.

    Generic placeholder speakers (``Unknown`` / ``Mówca``) are omitted cleanly so
    single-track Whisper transcripts read naturally.
    """
    lines: list[str] = []
    for utt in utterances:
        text = utt.text.strip()
        if not text:
            continue
        parts: list[str] = []
        if utt.start_sec is not None:
            parts.append(f"[{format_timestamp(utt.start_sec)}]")
        if _is_named_speaker(utt.speaker):
            parts.append(f"{utt.speaker.strip()}: {text}")
        else:
            parts.append(text)
        lines.append(" ".join(parts))

    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def export_transcript_vtt(utterances: Sequence[Utterance]) -> str:
    """Export utterances as a valid ``WEBVTT`` file with ``HH:MM:SS.mmm`` cues."""
    valid_utterances = [u for u in utterances if u.text.strip()]
    if not valid_utterances:
        return "WEBVTT\n"

    cues: list[str] = ["WEBVTT"]
    prev_end = 0.0

    for idx, utt in enumerate(valid_utterances):
        start_sec = (
            max(0.0, float(utt.start_sec))
            if utt.start_sec is not None
            else prev_end
        )

        if utt.end_sec is not None and float(utt.end_sec) > start_sec:
            end_sec = float(utt.end_sec)
        else:
            next_start: float | None = None
            if idx + 1 < len(valid_utterances):
                candidate = valid_utterances[idx + 1].start_sec
                if candidate is not None and float(candidate) > start_sec:
                    next_start = float(candidate)
            end_sec = next_start if next_start is not None else start_sec + 3.0

        prev_end = end_sec
        text = utt.text.strip()
        cue_text = f"{utt.speaker.strip()}: {text}" if _is_named_speaker(utt.speaker) else text
        cue = (
            f"{_format_vtt_timestamp(start_sec)} --> {_format_vtt_timestamp(end_sec)}\n"
            f"{cue_text}"
        )
        cues.append(cue)

    return "\n\n".join(cues) + "\n"
