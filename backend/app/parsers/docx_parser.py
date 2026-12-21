"""Microsoft Word (.docx) transcript parser supporting both paragraphs and transcript tables."""

from __future__ import annotations

import io
import re
from typing import Any

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from backend.app.parsers.normalizer import (
    DEFAULT_SPEAKER,
    TIMESTAMP_PATTERN,
    RawUtterance,
    extract_speaker_prefix,
    is_valid_speaker_name,
    normalize_whitespace,
    parse_timestamp,
)
from backend.app.parsers.txt_parser import parse_txt_raw

_TS_RANGE_RE = re.compile(
    rf"^\s*[\[(]?(?P<start>{TIMESTAMP_PATTERN})"
    rf"(?:\s*(?:-|–|-->)\s*(?P<end>{TIMESTAMP_PATTERN}))?[\])]?\s*$"
)
_TS_INLINE_SEARCH_RE = re.compile(
    rf"[\[(]?(?P<start>{TIMESTAMP_PATTERN})"
    rf"(?:\s*(?:-|–|-->)\s*(?P<end>{TIMESTAMP_PATTERN}))?[\])]?"
)

_HEADER_TIME_WORDS = frozenset(
    {"time", "timestamp", "start", "start time", "czas", "znacznik", "godzina"}
)
_HEADER_END_WORDS = frozenset({"end", "end time", "koniec"})
_HEADER_SPEAKER_WORDS = frozenset(
    {"speaker", "name", "participant", "user", "mówca", "mowca", "uczestnik", "osoba", "autor"}
)
_HEADER_TEXT_WORDS = frozenset(
    {
        "text",
        "transcript",
        "utterance",
        "content",
        "message",
        "dialogue",
        "wypowiedź",
        "wypowiedz",
        "treść",
        "tresc",
        "tekst",
    }
)


def _parse_ts_cell(cell_text: str) -> tuple[float | None, float | None]:
    match = _TS_RANGE_RE.match(cell_text.strip())
    if not match:
        return None, None
    start_sec = parse_timestamp(match.group("start"))
    end_sec = parse_timestamp(match.group("end")) if match.group("end") else None
    return start_sec, end_sec


def _extract_speaker_and_ts_from_cell(
    cell_text: str,
) -> tuple[str | None, float | None, float | None]:
    """Parse combined 2-col cell like ``'Jan Kowalski\\n00:01:12'`` or ``'Jan (00:01:12)'``."""
    stripped = cell_text.strip()
    if not stripped:
        return None, None, None

    # Pure timestamp cell?
    start_sec, end_sec = _parse_ts_cell(stripped)
    if start_sec is not None:
        return None, start_sec, end_sec

    # Search for an embedded timestamp in the cell
    match = _TS_INLINE_SEARCH_RE.search(stripped)
    if match:
        start_sec = parse_timestamp(match.group("start"))
        end_sec = parse_timestamp(match.group("end")) if match.group("end") else None
        remainder = (stripped[: match.start()] + " " + stripped[match.end() :]).strip()
        remainder = remainder.strip(" -–:()[]\t\n")
        speaker = normalize_whitespace(remainder) if remainder else None
        return speaker, start_sec, end_sec

    return normalize_whitespace(stripped), None, None


def _detect_header_mapping(cells: list[str]) -> dict[str, int] | None:
    """Detect whether the first row of a table is a header row and map column indices."""
    mapping: dict[str, int] = {}
    matches = 0
    for idx, raw in enumerate(cells):
        label = normalize_whitespace(raw).lower().rstrip(":")
        if label in _HEADER_TIME_WORDS and "start" not in mapping:
            mapping["start"] = idx
            matches += 1
        elif label in _HEADER_END_WORDS and "end" not in mapping:
            mapping["end"] = idx
            matches += 1
        elif label in _HEADER_SPEAKER_WORDS and "speaker" not in mapping:
            mapping["speaker"] = idx
            matches += 1
        elif label in _HEADER_TEXT_WORDS and "text" not in mapping:
            mapping["text"] = idx
            matches += 1

    # Require at least 2 recognized header columns to treat row as header
    return mapping if matches >= 2 else None


def _parse_table(table: Table) -> list[RawUtterance]:
    rows_cells: list[list[str]] = []
    for row in table.rows:
        seen_tcs: set[Any] = set()
        cells: list[str] = []
        for cell in row.cells:
            tc = cell._tc
            if tc in seen_tcs:
                continue
            seen_tcs.add(tc)
            cells.append(cell.text.strip())
        if any(cells):
            rows_cells.append(cells)

    if not rows_cells:
        return []

    header_map = _detect_header_mapping(rows_cells[0])
    data_rows = rows_cells[1:] if header_map is not None else rows_cells

    utterances: list[RawUtterance] = []
    for cells in data_rows:
        if header_map is not None:
            start_sec: float | None = None
            end_sec: float | None = None
            speaker: str | None = None
            text = ""

            if "start" in header_map and header_map["start"] < len(cells):
                start_sec, parsed_end = _parse_ts_cell(cells[header_map["start"]])
                if parsed_end is not None:
                    end_sec = parsed_end
            if "end" in header_map and header_map["end"] < len(cells):
                end_parsed, _ = _parse_ts_cell(cells[header_map["end"]])
                if end_parsed is not None:
                    end_sec = end_parsed
            if "speaker" in header_map and header_map["speaker"] < len(cells):
                sp_cell = cells[header_map["speaker"]]
                sp_name, sp_start, sp_end = _extract_speaker_and_ts_from_cell(sp_cell)
                speaker = sp_name
                if start_sec is None and sp_start is not None:
                    start_sec = sp_start
                if end_sec is None and sp_end is not None:
                    end_sec = sp_end
            if "text" in header_map and header_map["text"] < len(cells):
                text = normalize_whitespace(cells[header_map["text"]])

            if not text:
                continue
            if speaker is None:
                extracted_sp, stripped_body = extract_speaker_prefix(text)
                if extracted_sp is not None and stripped_body:
                    speaker = extracted_sp
                    text = stripped_body
            utterances.append(
                RawUtterance(
                    speaker=speaker or DEFAULT_SPEAKER,
                    text=text,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    allow_merge_without_timestamps=True,
                )
            )
            continue

        # Heuristic layout detection (no explicit header row)
        ncols = len(cells)
        if ncols == 1:
            utterances.extend(parse_txt_raw(cells[0]))
            continue

        if ncols == 2:
            c0, c1 = cells[0], cells[1]
            c1_clean = normalize_whitespace(c1)
            if not c1_clean:
                continue

            ts0_start, ts0_end = _parse_ts_cell(c0)
            if ts0_start is not None:
                # [Timestamp, Speaker: Text] or [Timestamp, Text]
                extracted_sp, stripped_body = extract_speaker_prefix(c1_clean)
                utterances.append(
                    RawUtterance(
                        speaker=extracted_sp or DEFAULT_SPEAKER,
                        text=stripped_body if extracted_sp else c1_clean,
                        start_sec=ts0_start,
                        end_sec=ts0_end,
                        allow_merge_without_timestamps=True,
                    )
                )
            else:
                # [Speaker (+ optional Timestamp), Text]
                sp_name, sp_start, sp_end = _extract_speaker_and_ts_from_cell(c0)
                utterances.append(
                    RawUtterance(
                        speaker=sp_name or DEFAULT_SPEAKER,
                        text=c1_clean,
                        start_sec=sp_start,
                        end_sec=sp_end,
                        allow_merge_without_timestamps=True,
                    )
                )
            continue

        if ncols == 3:
            c0, c1, c2 = cells[0], cells[1], cells[2]
            c2_clean = normalize_whitespace(c2)
            if not c2_clean:
                continue

            ts0_start, ts0_end = _parse_ts_cell(c0)
            ts1_start, ts1_end = _parse_ts_cell(c1)
            if ts0_start is not None:
                # [Timestamp, Speaker, Text]
                sp = normalize_whitespace(c1) or DEFAULT_SPEAKER
                utterances.append(
                    RawUtterance(
                        speaker=sp,
                        text=c2_clean,
                        start_sec=ts0_start,
                        end_sec=ts0_end,
                        allow_merge_without_timestamps=True,
                    )
                )
            elif ts1_start is not None:
                # [Speaker, Timestamp, Text]
                sp = normalize_whitespace(c0) or DEFAULT_SPEAKER
                utterances.append(
                    RawUtterance(
                        speaker=sp,
                        text=c2_clean,
                        start_sec=ts1_start,
                        end_sec=ts1_end,
                        allow_merge_without_timestamps=True,
                    )
                )
            else:
                # Fallback: [Speaker, Extra, Text]
                sp = normalize_whitespace(c0) if is_valid_speaker_name(c0) else DEFAULT_SPEAKER
                body = (
                    normalize_whitespace(f"{c1} {c2}")
                    if sp != DEFAULT_SPEAKER
                    else normalize_whitespace(" ".join(cells))
                )
                utterances.append(
                    RawUtterance(
                        speaker=sp,
                        text=body,
                        start_sec=None,
                        end_sec=None,
                        allow_merge_without_timestamps=True,
                    )
                )
            continue

        # 4+ columns: check [Start, End, Speaker, Text]
        ts0_start, _ = _parse_ts_cell(cells[0])
        ts1_start, _ = _parse_ts_cell(cells[1])
        if ts0_start is not None and ts1_start is not None:
            sp = normalize_whitespace(cells[2]) or DEFAULT_SPEAKER
            body = normalize_whitespace(" ".join(cells[3:]))
            if body:
                utterances.append(
                    RawUtterance(
                        speaker=sp,
                        text=body,
                        start_sec=ts0_start,
                        end_sec=ts1_start,
                        allow_merge_without_timestamps=True,
                    )
                )
        else:
            body = normalize_whitespace(cells[-1])
            if body:
                sp_name, sp_start, sp_end = _extract_speaker_and_ts_from_cell(cells[0])
                utterances.append(
                    RawUtterance(
                        speaker=sp_name or DEFAULT_SPEAKER,
                        text=body,
                        start_sec=sp_start,
                        end_sec=sp_end,
                        allow_merge_without_timestamps=True,
                    )
                )

    return utterances


def _is_heading_paragraph(paragraph: Paragraph) -> bool:
    style: Any = paragraph.style
    style_name = (getattr(style, "name", "") or "").lower()
    return (
        style_name.startswith("heading")
        or style_name == "title"
        or style_name == "subtitle"
    )


def parse_docx_raw(content: bytes) -> list[RawUtterance]:
    """Parse a ``.docx`` file (paragraphs and/or transcript tables) into ``RawUtterance``s."""
    if not isinstance(content, (bytes, bytearray)):
        raise ValueError("DOCX parser requires raw bytes content.")

    doc = Document(io.BytesIO(bytes(content)))

    # Collect body blocks in exact document order
    blocks: list[tuple[str, Any]] = []
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            if para.text.strip():
                blocks.append(("p", para))
        elif isinstance(child, CT_Tbl):
            blocks.append(("t", Table(child, doc)))

    has_non_heading_content = any(
        kind == "t" or (kind == "p" and not _is_heading_paragraph(obj))
        for kind, obj in blocks
    )

    utterances: list[RawUtterance] = []
    para_buffer: list[str] = []

    def _flush_paragraphs() -> None:
        if not para_buffer:
            return
        # Join paragraphs with blank lines so plain paragraphs remain separate utterances,
        # while Teams header-only paragraphs ("Jan Kowalski 0:12") still attach to the next body.
        joined = "\n\n".join(para_buffer)
        utterances.extend(parse_txt_raw(joined))
        para_buffer.clear()

    for kind, obj in blocks:
        if kind == "p":
            if has_non_heading_content and _is_heading_paragraph(obj):
                continue
            para_buffer.append(obj.text.strip())
        elif kind == "t":
            _flush_paragraphs()
            utterances.extend(_parse_table(obj))

    _flush_paragraphs()
    return utterances
