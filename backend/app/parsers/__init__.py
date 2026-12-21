"""Stage 1 transcript parsers and normalizer package."""

from __future__ import annotations

import re
from pathlib import Path
from typing import cast

from backend.app.models.schemas import ParsedTranscript, SourceFormat
from backend.app.parsers.docx_parser import parse_docx_raw
from backend.app.parsers.normalizer import (
    RawUtterance,
    clean_fillers,
    detect_language,
    normalize_utterances,
)
from backend.app.parsers.srt_parser import parse_srt_raw
from backend.app.parsers.txt_parser import parse_txt_raw
from backend.app.parsers.vtt_parser import parse_vtt_raw

_VALID_FORMATS: frozenset[str] = frozenset({"txt", "vtt", "srt", "docx", "paste"})
_EXT_TO_FORMAT: dict[str, SourceFormat] = {
    ".txt": "txt",
    ".vtt": "vtt",
    ".srt": "srt",
    ".docx": "docx",
}

_SRT_SNIFF_RE = re.compile(
    r"\d{1,2}:\d{2}:\d{2},\d{3}\s*-->\s*\d{1,2}:\d{2}:\d{2},\d{3}"
)
_VTT_SNIFF_RE = re.compile(
    r"(?:\d{1,2}:)?\d{2}:\d{2}\.\d{3}\s*-->\s*(?:\d{1,2}:)?\d{2}:\d{2}\.\d{3}"
)


def _decode_bytes(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            pass
    for encoding in ("utf-8-sig", "cp1250", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _detect_format(
    content: str | bytes,
    filename: str | None = None,
    source_format: str | None = None,
) -> SourceFormat:
    if source_format is not None:
        normalized = source_format.strip().lower().lstrip(".")
        if normalized not in _VALID_FORMATS:
            raise ValueError(f"Unsupported transcript source_format: {source_format!r}")
        return cast(SourceFormat, normalized)

    if filename:
        ext = Path(filename).suffix.lower()
        if ext in _EXT_TO_FORMAT:
            return _EXT_TO_FORMAT[ext]

    # Content sniffing
    if isinstance(content, (bytes, bytearray)):
        if bytes(content[:4]) == b"PK\x03\x04":
            return "docx"
        text_preview = _decode_bytes(bytes(content))
    else:
        text_preview = content

    stripped = text_preview.lstrip("\ufeff").lstrip()
    if stripped.upper().startswith("WEBVTT"):
        return "vtt"
    if _SRT_SNIFF_RE.search(stripped):
        return "srt"
    if _VTT_SNIFF_RE.search(stripped):
        return "vtt"

    return "paste" if filename is None else "txt"


def parse_transcript(
    content: str | bytes,
    filename: str | None = None,
    source_format: str | None = None,
) -> ParsedTranscript:
    """Parse and normalize a transcript from ``.txt``, ``.vtt``, ``.srt``, ``.docx``, or paste."""
    resolved_format = _detect_format(content, filename=filename, source_format=source_format)

    raw_utterances: list[RawUtterance]
    if resolved_format == "docx":
        if not isinstance(content, (bytes, bytearray)):
            raise ValueError("DOCX transcripts must be provided as bytes.")
        raw_utterances = parse_docx_raw(bytes(content))
    else:
        text = _decode_bytes(bytes(content)) if isinstance(content, (bytes, bytearray)) else content
        if resolved_format == "vtt":
            raw_utterances = parse_vtt_raw(text)
        elif resolved_format == "srt":
            raw_utterances = parse_srt_raw(text)
        else:
            raw_utterances = parse_txt_raw(text)

    return normalize_utterances(raw_utterances, source_format=resolved_format)


__all__ = [
    "RawUtterance",
    "clean_fillers",
    "detect_language",
    "normalize_utterances",
    "parse_docx_raw",
    "parse_srt_raw",
    "parse_transcript",
    "parse_txt_raw",
    "parse_vtt_raw",
]
