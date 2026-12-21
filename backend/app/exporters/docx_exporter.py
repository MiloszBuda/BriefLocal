"""Polished Word (.docx) exporter for personalized meeting minutes."""

from __future__ import annotations

import io
import re

from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from backend.app.models.schemas import BulletItem, MinutesDocument

from .markdown_exporter import format_citations

_PRIMARY_HEX = "1E3A8A"
_SUBTLE_BG_HEX = "F1F5F9"
_BORDER_HEX = "CBD5E1"
_PRIMARY_RGB = RGBColor(0x1E, 0x3A, 0x8A)
_MUTED_RGB = RGBColor(0x64, 0x74, 0x8B)
_AMBER_RGB = RGBColor(0xB4, 0x53, 0x09)
_RED_RGB = RGBColor(0xB9, 0x1C, 0x1C)
_TEXT_RGB = RGBColor(0x0F, 0x17, 0x2A)
_XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _sanitize_xml(text: str) -> str:
    """Strip XML 1.0 illegal control characters that make lxml/python-docx fail."""
    return _XML_ILLEGAL_RE.sub("", text)


def _set_cell_shading(cell: object, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)  # type: ignore[attr-defined]


def _set_cell_margins(
    cell: object,
    top: int = 80,
    bottom: int = 80,
    left: int = 120,
    right: int = 120,
) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()  # type: ignore[attr-defined]
    tc_mar = OxmlElement("w:tcMar")
    for side, value in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _set_table_borders(table: object, color: str = _BORDER_HEX) -> None:
    tbl_pr = table._tbl.tblPr  # type: ignore[attr-defined]
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)


def _add_section_heading(document: Document, title: str) -> None:
    heading = document.add_heading(_sanitize_xml(title), level=1)
    heading.paragraph_format.space_before = Pt(14)
    heading.paragraph_format.space_after = Pt(6)
    for run in heading.runs:
        run.font.name = "Calibri"
        run.font.color.rgb = _PRIMARY_RGB
        run.font.size = Pt(13)


def _append_bullet_metadata(paragraph: object, item: BulletItem, *, is_en: bool) -> None:
    if item.is_deep_scan:
        ds_run = paragraph.add_run(" [Deep Scan]")  # type: ignore[attr-defined]
        ds_run.bold = True
        ds_run.font.size = Pt(9)
        ds_run.font.color.rgb = _PRIMARY_RGB

    if item.verification_status == "partial":
        label = "Partial" if is_en else "Częściowo potwierdzone"
        badge = paragraph.add_run(f" [{label}]")  # type: ignore[attr-defined]
        badge.bold = True
        badge.font.size = Pt(9)
        badge.font.color.rgb = _AMBER_RGB
        if item.verification_note:
            clean_note = _sanitize_xml(item.verification_note).strip()
            if clean_note:
                note = paragraph.add_run(f" ({clean_note})")  # type: ignore[attr-defined]
                note.italic = True
                note.font.size = Pt(9)
                note.font.color.rgb = _AMBER_RGB
    elif item.verification_status == "unsupported":
        label = "Unsupported" if is_en else "Wymaga sprawdzenia"
        badge = paragraph.add_run(f" [{label}]")  # type: ignore[attr-defined]
        badge.bold = True
        badge.font.size = Pt(9)
        badge.font.color.rgb = _RED_RGB
        if item.verification_note:
            clean_note = _sanitize_xml(item.verification_note).strip()
            if clean_note:
                note = paragraph.add_run(f" ({clean_note})")  # type: ignore[attr-defined]
                note.italic = True
                note.font.size = Pt(9)
                note.font.color.rgb = _RED_RGB

    cites = _sanitize_xml(format_citations(item))
    if cites:
        cite_run = paragraph.add_run(f"  {cites}")  # type: ignore[attr-defined]
        cite_run.font.size = Pt(8.5)
        cite_run.font.color.rgb = _MUTED_RGB


def _add_bullet_section(
    document: Document,
    title: str,
    items: list[BulletItem],
    empty_label: str,
    *,
    is_en: bool,
) -> None:
    _add_section_heading(document, title)
    if not items:
        p = document.add_paragraph(_sanitize_xml(empty_label))
        if p.runs:
            p.runs[0].italic = True
            p.runs[0].font.color.rgb = _MUTED_RGB
        return

    for item in items:
        p = document.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(4)
        text_run = p.add_run(_sanitize_xml(item.text).strip())
        text_run.font.size = Pt(10.5)
        text_run.font.color.rgb = _TEXT_RGB
        _append_bullet_metadata(p, item, is_en=is_en)


def export_docx(doc: MinutesDocument) -> bytes:
    """Generate a polished Microsoft Word (``.docx``) document as bytes."""
    is_en = doc.output_language == "en"
    document = Document()

    # Configure base styles & page margins
    for section in document.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)

    normal_style = document.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)
    normal_style.font.color.rgb = _TEXT_RGB

    # Document Title
    title_p = document.add_heading(_sanitize_xml(doc.meeting_title), level=0)
    title_p.paragraph_format.space_after = Pt(6)
    for run in title_p.runs:
        run.font.name = "Calibri"
        run.font.color.rgb = _PRIMARY_RGB
        run.font.size = Pt(20)

    # Metadata box (1x1 shaded table for clean visual presentation)
    meta_table = document.add_table(rows=1, cols=1)
    meta_table.autofit = True
    _set_table_borders(meta_table, color=_BORDER_HEX)
    meta_cell = meta_table.cell(0, 0)
    _set_cell_shading(meta_cell, _SUBTLE_BG_HEX)
    _set_cell_margins(meta_cell, top=100, bottom=100, left=140, right=140)
    meta_p = meta_cell.paragraphs[0]
    meta_p.paragraph_format.space_after = Pt(0)

    role_label = "Role perspective: " if is_en else "Perspektywa roli: "
    lang_label = "  |  Output language: " if is_en else "  |  Język dokumentu: "
    counts_label = (
        f"  |  Decisions: {len(doc.decisions)}, Action items: {len(doc.action_items)}"
        if is_en
        else f"  |  Decyzje: {len(doc.decisions)}, Zadania: {len(doc.action_items)}"
    )

    r1 = meta_p.add_run(role_label)
    r1.bold = True
    r1.font.size = Pt(9.5)
    r2 = meta_p.add_run(_sanitize_xml(doc.role_name))
    r2.font.size = Pt(9.5)

    r3 = meta_p.add_run(lang_label)
    r3.bold = True
    r3.font.size = Pt(9.5)
    r4 = meta_p.add_run(doc.output_language.upper())
    r4.font.size = Pt(9.5)

    r5 = meta_p.add_run(counts_label)
    r5.font.size = Pt(9.5)
    r5.font.color.rgb = _MUTED_RGB

    # 1. Executive Summary
    _add_section_heading(
        document,
        "Executive Summary" if is_en else "Podsumowanie wykonawcze",
    )
    summary_p = document.add_paragraph(_sanitize_xml(doc.executive_summary).strip() or "—")
    summary_p.paragraph_format.space_after = Pt(6)

    # 2. For You
    _add_bullet_section(
        document,
        f"For You ({doc.role_name})" if is_en else f"Dla Ciebie ({doc.role_name})",
        doc.for_you,
        "No role-specific highlights." if is_en else "Brak wyróżnionych punktów dla roli.",
        is_en=is_en,
    )

    # 3. Decisions
    _add_bullet_section(
        document,
        "Decisions" if is_en else "Decyzje",
        doc.decisions,
        "No formal decisions recorded." if is_en else "Brak formalnych decyzji.",
        is_en=is_en,
    )

    # 4. Action Items Table
    _add_section_heading(
        document,
        "Action Items" if is_en else "Zadania (Action Items)",
    )
    if not doc.action_items:
        p = document.add_paragraph("No action items." if is_en else "Brak przypisanych zadań.")
        if p.runs:
            p.runs[0].italic = True
            p.runs[0].font.color.rgb = _MUTED_RGB
    else:
        headers = (
            ("Owner", "Task", "Deadline", "Source")
            if is_en
            else ("Kto", "Zadanie", "Termin", "Źródło")
        )
        col_widths = (Inches(1.2), Inches(3.2), Inches(1.1), Inches(1.3))
        table = document.add_table(rows=1, cols=4)
        table.autofit = False
        _set_table_borders(table, color=_BORDER_HEX)

        hdr_cells = table.rows[0].cells
        for idx, text in enumerate(headers):
            cell = hdr_cells[idx]
            cell.width = col_widths[idx]
            _set_cell_shading(cell, _PRIMARY_HEX)
            _set_cell_margins(cell, top=90, bottom=90, left=100, right=100)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(text)
            run.bold = True
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        for row_idx, action in enumerate(doc.action_items):
            row_cells = table.add_row().cells
            row_bg = _SUBTLE_BG_HEX if row_idx % 2 == 1 else "FFFFFF"
            values = (
                _sanitize_xml(action.owner or "—").strip() or "—",
                _sanitize_xml(action.task or action.text or "—").strip() or "—",
                _sanitize_xml(action.deadline or "—").strip() or "—",
                _sanitize_xml(format_citations(action) or "—").strip() or "—",
            )
            for col_idx, val in enumerate(values):
                cell = row_cells[col_idx]
                cell.width = col_widths[col_idx]
                _set_cell_shading(cell, row_bg)
                _set_cell_margins(cell, top=80, bottom=80, left=100, right=100)
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                run = p.add_run(val)
                run.font.size = Pt(9.5)
                if col_idx == 3:
                    run.font.color.rgb = _MUTED_RGB
                    run.font.size = Pt(8.5)
                elif col_idx == 1:
                    if action.verification_status in ("partial", "unsupported"):
                        badge_label = (
                            ("Partial" if is_en else "Częściowe")
                            if action.verification_status == "partial"
                            else ("Unsupported" if is_en else "Niepotwierdzone")
                        )
                        badge_run = p.add_run(f" [{badge_label}]")
                        badge_run.bold = True
                        badge_run.font.size = Pt(8.5)
                        badge_run.font.color.rgb = (
                            _AMBER_RGB
                            if action.verification_status == "partial"
                            else _RED_RGB
                        )

    # 5. Risks & Open Questions
    _add_bullet_section(
        document,
        "Risks & Open Questions" if is_en else "Ryzyka i pytania otwarte",
        doc.risks_and_questions,
        "No risks or open questions identified."
        if is_en
        else "Brak zidentyfikowanych ryzyk i pytań otwartych.",
        is_en=is_en,
    )

    # 6. Other Topics
    _add_bullet_section(
        document,
        "Other Topics" if is_en else "Pozostałe istotne tematy",
        doc.other_topics,
        "No additional topics." if is_en else "Brak dodatkowych tematów.",
        is_en=is_en,
    )

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()
