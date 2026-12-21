"""WebVTT (.vtt) transcript parser supporting Microsoft Teams and Zoom formats."""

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

# WebVTT timing line: HH:MM:SS.mmm --> HH:MM:SS.mmm [settings]  OR  MM:SS.mmm --> MM:SS.mmm
_VTT_TIMING_RE = re.compile(
    rf"^\s*(?P<start>{TIMESTAMP_PATTERN})\s*-->\s*(?P<end>{TIMESTAMP_PATTERN})(?:\s+.*)?$"
)

# Voice span tag: <v Speaker Name> or <v.class1.class2 Speaker Name>
_VOICE_TAG_RE = re.compile(r"<v(?:\.[^\s>]+)*\s+([^>]+?)>", re.IGNORECASE)

# Any other inline WebVTT tag (<b>, <i>, <u>, <c.color>, <lang>, </v>, <00:01:23.456>, etc.)
_VTT_TAG_RE = re.compile(
    r"</?(?:v|c|i|b|u|ruby|rt|lang)(?:\.[^>\s]*)*(?:\s+[^>]*)?>"
    r"|<\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}>",
    re.IGNORECASE,
)


def _clean_vtt_text(raw: str) -> str:
    cleaned = _VTT_TAG_RE.sub("", raw)
    cleaned = html.unescape(cleaned)
    return normalize_whitespace(cleaned)


def _extract_cue_utterances(
    payload_lines: list[str],
    start_sec: float | None,
    end_sec: float | None,
) -> list[RawUtterance]:
    joined = " ".join(line.strip() for line in payload_lines if line.strip())
    if not joined:
        return []

    voice_matches = list(_VOICE_TAG_RE.finditer(joined))
    if voice_matches:
        results: list[RawUtterance] = []
        for idx, match in enumerate(voice_matches):
            speaker = normalize_whitespace(html.unescape(match.group(1))) or DEFAULT_SPEAKER
            seg_start = match.end()
            seg_end = (
                voice_matches[idx + 1].start()
                if idx + 1 < len(voice_matches)
                else len(joined)
            )
            segment = joined[seg_start:seg_end]
            text = _clean_vtt_text(segment)
            if text:
                results.append(
                    RawUtterance(
                        speaker=speaker,
                        text=text,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        allow_merge_without_timestamps=True,
                    )
                )
        return results

    # No <v> tag -> strip any formatting tags and try Zoom-style "Speaker Name: text"
    cleaned = _clean_vtt_text(joined)
    if not cleaned:
        return []

    speaker, body = extract_speaker_prefix(cleaned)
    if speaker is not None and body:
        return [
            RawUtterance(
                speaker=speaker,
                text=body,
                start_sec=start_sec,
                end_sec=end_sec,
                allow_merge_without_timestamps=True,
            )
        ]

    return [
        RawUtterance(
            speaker=DEFAULT_SPEAKER,
            text=cleaned,
            start_sec=start_sec,
            end_sec=end_sec,
            allow_merge_without_timestamps=True,
        )
    ]


def parse_vtt_raw(text: str) -> list[RawUtterance]:
    """Parse WebVTT content into intermediate ``RawUtterance`` entries."""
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

        # Skip WEBVTT header block, NOTE comments, STYLE, and REGION blocks until next blank line
        upper = line.upper()
        if (
            upper == "WEBVTT"
            or upper.startswith("WEBVTT ")
            or upper.startswith("WEBVTT\t")
            or upper == "NOTE"
            or upper.startswith("NOTE ")
            or upper.startswith("NOTE\t")
            or upper == "STYLE"
            or upper.startswith("STYLE ")
            or upper == "REGION"
            or upper.startswith("REGION ")
        ):
            i += 1
            while i < n and lines[i].strip():
                i += 1
            continue

        # Check if current line is a timing line
        timing_match = _VTT_TIMING_RE.match(line)
        if not timing_match:
            # Could be an optional cue identifier right before the timing line
            if i + 1 < n and _VTT_TIMING_RE.match(lines[i + 1].strip()):
                i += 1
                timing_match = _VTT_TIMING_RE.match(lines[i].strip())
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
            # Stop if another cue timing starts without a blank line
            if _VTT_TIMING_RE.match(curr):
                break
            # Stop if next lines form a cue-ID + timing line without a blank line
            if "-->" not in curr and i + 1 < n and _VTT_TIMING_RE.match(lines[i + 1].strip()):
                break
            payload_lines.append(curr)
            i += 1

        utterances.extend(_extract_cue_utterances(payload_lines, start_sec, end_sec))

    return utterances
