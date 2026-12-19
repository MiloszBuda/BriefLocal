"""Plain text and pasted transcript parser."""

from __future__ import annotations

import re

from backend.app.parsers.normalizer import (
    DEFAULT_SPEAKER,
    TIMESTAMP_PATTERN,
    RawUtterance,
    extract_speaker_prefix,
    is_valid_speaker_name,
    normalize_whitespace,
    parse_timestamp,
)

# 1. [HH:MM:SS] Speaker: text  OR  [HH:MM:SS - HH:MM:SS] Speaker: text  OR  (HH:MM:SS) Speaker: text
_BRACKET_TS_SPEAKER_RE = re.compile(
    rf"^\s*[\[(](?P<start>{TIMESTAMP_PATTERN})"
    rf"(?:\s*(?:-|–|-->)\s*(?P<end>{TIMESTAMP_PATTERN}))?[\])]\s*"
    rf"(?:[-–]\s*)?(?P<rest>.+)$"
)

# 2. HH:MM:SS Speaker: text  OR  HH:MM Speaker: text  OR  HH:MM:SS - HH:MM:SS Speaker: text
_BARE_TS_SPEAKER_RE = re.compile(
    rf"^\s*(?P<start>{TIMESTAMP_PATTERN})"
    rf"(?:\s*(?:-|–|-->)\s*(?P<end>{TIMESTAMP_PATTERN}))?"
    rf"(?:\s+[-–]\s+|\s+)(?P<rest>.+)$"
)

# 3. Speaker (HH:MM:SS): text  OR  Speaker [HH:MM:SS]: text  OR  Speaker (HH:MM:SS - HH:MM:SS): text
_SPEAKER_TS_INLINE_RE = re.compile(
    rf"^\s*(?P<speaker>[^:\[\]()\n]+?)\s*[\[(](?P<start>{TIMESTAMP_PATTERN})"
    rf"(?:\s*(?:-|–|-->)\s*(?P<end>{TIMESTAMP_PATTERN}))?[\])]\s*:\s*(?P<text>.*)$"
)

# 4. Header-only line: "Speaker  00:12" or "Speaker (00:01:12)" or "Speaker [00:01:12]"
_SPEAKER_TS_HEADER_RE = re.compile(
    rf"^\s*(?P<speaker>[^:\[\]()\n]+?)\s+"
    rf"[\[(]?(?P<start>{TIMESTAMP_PATTERN})"
    rf"(?:\s*(?:-|–|-->)\s*(?P<end>{TIMESTAMP_PATTERN}))?[\])]?\s*:?\s*$"
)


def _strip_bom_and_normalize_newlines(text: str) -> str:
    if text.startswith("\ufeff"):
        text = text[1:]
    return text.replace("\r\n", "\n").replace("\r", "\n")


def parse_txt_raw(text: str) -> list[RawUtterance]:
    """Parse plain-text or pasted transcripts into intermediate ``RawUtterance`` entries."""
    normalized = _strip_bom_and_normalize_newlines(text)
    lines = normalized.split("\n")

    utterances: list[RawUtterance] = []
    saw_speaker_header = False
    pending_blank = False
    pending_empty_header = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            pending_blank = True
            continue

        # Pattern 3: Speaker (HH:MM:SS): text
        m_sp_ts = _SPEAKER_TS_INLINE_RE.match(line)
        if m_sp_ts and is_valid_speaker_name(m_sp_ts.group("speaker")):
            speaker = normalize_whitespace(m_sp_ts.group("speaker"))
            start_sec = parse_timestamp(m_sp_ts.group("start"))
            end_sec = parse_timestamp(m_sp_ts.group("end")) if m_sp_ts.group("end") else None
            body = m_sp_ts.group("text").strip()
            utterances.append(
                RawUtterance(
                    speaker=speaker,
                    text=body,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    allow_merge_without_timestamps=True,
                )
            )
            saw_speaker_header = True
            pending_blank = False
            pending_empty_header = not bool(body)
            continue

        # Pattern 1: [HH:MM:SS] Speaker: text  (or [HH:MM:SS] text)
        m_br = _BRACKET_TS_SPEAKER_RE.match(line)
        if m_br:
            start_sec = parse_timestamp(m_br.group("start"))
            end_sec = parse_timestamp(m_br.group("end")) if m_br.group("end") else None
            rest = m_br.group("rest").strip()
            speaker, body = extract_speaker_prefix(rest)
            if speaker is not None:
                utterances.append(
                    RawUtterance(
                        speaker=speaker,
                        text=body,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        allow_merge_without_timestamps=True,
                    )
                )
                saw_speaker_header = True
                pending_blank = False
                pending_empty_header = not bool(body)
                continue
            # Bracketed timestamp without explicit speaker (e.g. "[00:00:12] Hello world")
            utterances.append(
                RawUtterance(
                    speaker=DEFAULT_SPEAKER,
                    text=rest,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    allow_merge_without_timestamps=False,
                )
            )
            pending_blank = False
            pending_empty_header = False
            continue

        # Pattern 2: HH:MM(:SS) Speaker: text
        m_bare = _BARE_TS_SPEAKER_RE.match(line)
        if m_bare:
            start_sec = parse_timestamp(m_bare.group("start"))
            end_sec = parse_timestamp(m_bare.group("end")) if m_bare.group("end") else None
            rest = m_bare.group("rest").strip()
            speaker, body = extract_speaker_prefix(rest)
            if speaker is not None:
                utterances.append(
                    RawUtterance(
                        speaker=speaker,
                        text=body,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        allow_merge_without_timestamps=True,
                    )
                )
                saw_speaker_header = True
                pending_blank = False
                pending_empty_header = not bool(body)
                continue

        # Pattern 4: Header-only line "Jan Kowalski  00:12" (Otter / Teams pasted style)
        m_hdr = _SPEAKER_TS_HEADER_RE.match(line)
        if m_hdr and is_valid_speaker_name(m_hdr.group("speaker")):
            speaker = normalize_whitespace(m_hdr.group("speaker"))
            start_sec = parse_timestamp(m_hdr.group("start"))
            end_sec = parse_timestamp(m_hdr.group("end")) if m_hdr.group("end") else None
            utterances.append(
                RawUtterance(
                    speaker=speaker,
                    text="",
                    start_sec=start_sec,
                    end_sec=end_sec,
                    allow_merge_without_timestamps=True,
                )
            )
            saw_speaker_header = True
            pending_blank = False
            pending_empty_header = True
            continue

        # Pattern 5: Speaker: text (no timestamp)
        speaker, body = extract_speaker_prefix(line)
        if speaker is not None:
            utterances.append(
                RawUtterance(
                    speaker=speaker,
                    text=body,
                    start_sec=None,
                    end_sec=None,
                    allow_merge_without_timestamps=True,
                )
            )
            saw_speaker_header = True
            pending_blank = False
            pending_empty_header = not bool(body)
            continue

        # Pattern 6: Continuation line or speakerless plain paragraph
        if utterances and pending_empty_header:
            utterances[-1].text = line
            pending_empty_header = False
            pending_blank = False
            continue

        if utterances and not pending_blank:
            # Immediate line wrap inside the current utterance or paragraph
            utterances[-1].text = f"{utterances[-1].text} {line}".strip()
            continue

        if saw_speaker_header and utterances:
            # Blank-line-separated continuation paragraph in a speaker-labeled transcript
            utterances.append(
                RawUtterance(
                    speaker=utterances[-1].speaker,
                    text=line,
                    start_sec=None,
                    end_sec=None,
                    allow_merge_without_timestamps=False,
                )
            )
        else:
            # Speakerless plain paragraph
            utterances.append(
                RawUtterance(
                    speaker=DEFAULT_SPEAKER,
                    text=line,
                    start_sec=None,
                    end_sec=None,
                    allow_merge_without_timestamps=False,
                )
            )
        pending_blank = False
        pending_empty_header = False

    return [u for u in utterances if u.text.strip()]
