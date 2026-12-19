"""SubRip (.srt) subtitle/transcript parser."""

from __future__ import annotations

import html
import re

from backend.app.parsers.normalizer import (
    DEFAULT_SPEAKER,
    TIMESTAMP_PATTERN,
    RawUtterance,
    extract_speaker_prefix,
    normalize_whitespace,
    parse_timestamp,
)

# SRT timing line: HH:MM:SS,mmm --> HH:MM:SS,mmm (also tolerates '.' and MM:SS,mmm)
_SRT_TIMING_RE = re.compile(
    rf"^\s*(?P<start>{TIMESTAMP_PATTERN})\s*-->\s*(?P<end>{TIMESTAMP_PATTERN})(?:\s+.*)?$"
)

# Inline SRT formatting tags (<b>, <i>, <u>, <font ...>, </font>, ASS {\an8} overrides)
_SRT_HTML_TAG_RE = re.compile(r"</?(?:i|b|u|s|font|v)(?:\s+[^>]*)?>", re.IGNORECASE)
_SRT_ASS_TAG_RE = re.compile(r"\{\\[^}]*\}")
_SRT_VOICE_TAG_RE = re.compile(r"^<v(?:\.[^\s>]+)*\s+([^>]+?)>(.*)$", re.IGNORECASE)


def _clean_srt_text(raw: str) -> str:
    cleaned = _SRT_ASS_TAG_RE.sub("", raw)
    cleaned = _SRT_HTML_TAG_RE.sub("", cleaned)
    cleaned = html.unescape(cleaned)
    return normalize_whitespace(cleaned)


def parse_srt_raw(text: str) -> list[RawUtterance]:
    """Parse SubRip (.srt) content into intermediate ``RawUtterance`` entries."""
    if text.startswith("\ufeff"):
        text = text[1:]
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    utterances: list[RawUtterance] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        timing_match = _SRT_TIMING_RE.match(line)
        if not timing_match:
            # Skip optional numeric cue index immediately preceding a timing line
            if line.isdigit() and i + 1 < n and _SRT_TIMING_RE.match(lines[i + 1].strip()):
                i += 1
                timing_match = _SRT_TIMING_RE.match(lines[i].strip())
            else:
                i += 1
                continue

        assert timing_match is not None
        start_sec = parse_timestamp(timing_match.group("start"))
        end_sec = parse_timestamp(timing_match.group("end"))
        i += 1

        payload_lines: list[str] = []
        while i < n:
            curr = lines[i].strip()
            if not curr:
                break
            # Stop if next cue starts without an intervening blank line
            if _SRT_TIMING_RE.match(curr):
                break
            if curr.isdigit() and i + 1 < n and _SRT_TIMING_RE.match(lines[i + 1].strip()):
                break
            payload_lines.append(curr)
            i += 1

        joined = " ".join(payload_lines).strip()
        if not joined:
            continue

        # Handle optional <v Speaker>text</v>
        voice_match = _SRT_VOICE_TAG_RE.match(joined)
        if voice_match:
            speaker = normalize_whitespace(html.unescape(voice_match.group(1))) or DEFAULT_SPEAKER
            body = _clean_srt_text(voice_match.group(2))
            if body:
                utterances.append(
                    RawUtterance(
                        speaker=speaker,
                        text=body,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        allow_merge_without_timestamps=True,
                    )
                )
            continue

        cleaned = _clean_srt_text(joined)
        if not cleaned:
            continue

        # Strip optional broadcast chevron prefix ">> Speaker: text"
        if cleaned.startswith(">>"):
            cleaned = cleaned.lstrip(">").strip()

        speaker, body = extract_speaker_prefix(cleaned)
        if speaker is not None and body:
            utterances.append(
                RawUtterance(
                    speaker=speaker,
                    text=body,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    allow_merge_without_timestamps=True,
                )
            )
        else:
            utterances.append(
                RawUtterance(
                    speaker=DEFAULT_SPEAKER,
                    text=cleaned,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    allow_merge_without_timestamps=True,
                )
            )

    return utterances
