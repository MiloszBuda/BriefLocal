"""Comprehensive test suite for Stage 1 transcript parsers and text normalizer."""

from __future__ import annotations

import io

import pytest
from docx import Document

from backend.app.models.schemas import ParsedTranscript
from backend.app.parsers import (
    RawUtterance,
    clean_fillers,
    detect_language,
    normalize_utterances,
    parse_transcript,
)


def _assert_offset_invariants(parsed: ParsedTranscript) -> None:
    """Verify exact start_char/end_char invariants on every utterance."""
    assert len(parsed.utterances) > 0
    prev_end = -1
    for idx, u in enumerate(parsed.utterances):
        expected_code = f"U{idx + 1:04d}" if idx + 1 >= 1000 else f"U{idx + 1:03d}"
        assert u.utterance_code == expected_code
        assert u.seq_index == idx
        assert 0 <= u.start_char < u.end_char <= len(parsed.canonical_text)
        assert u.start_char > prev_end
        span = parsed.canonical_text[u.start_char : u.end_char]
        assert span.startswith(f"[{u.utterance_code}]")
        assert u.text in span
        assert span.endswith(u.text)
        prev_end = u.end_char
    assert prev_end == len(parsed.canonical_text)


def _make_docx_bytes(build_fn) -> bytes:
    doc = Document()
    build_fn(doc)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# TXT & Pasted Transcript Parser Tests
# ---------------------------------------------------------------------------


class TestTxtParser:
    def test_bracketed_hhmmss_format(self) -> None:
        raw = (
            "[00:00:12] Jan Kowalski: Dzień dobry wszystkim, zaczynamy spotkanie.\n"
            "[00:00:25] Anna Nowak: Cześć Jan, omówmy dzisiaj priorytety na kolejny kwartał.\n"
        )
        parsed = parse_transcript(raw, filename="meeting.txt")
        assert parsed.source_format == "txt"
        assert parsed.detected_language == "pl"
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Jan Kowalski"
        assert parsed.utterances[0].start_sec == pytest.approx(12.0)
        assert parsed.utterances[1].speaker == "Anna Nowak"
        assert parsed.utterances[1].start_sec == pytest.approx(25.0)
        assert "[U001] [00:00:12] Jan Kowalski:" in parsed.canonical_text
        _assert_offset_invariants(parsed)

    def test_bare_hhmm_speaker_format(self) -> None:
        raw = (
            "00:05 Alice: Welcome everyone to the weekly sync.\n"
            "01:30 Bob: Let us review the release milestones for next week.\n"
        )
        parsed = parse_transcript(raw, source_format="txt")
        assert parsed.source_format == "txt"
        assert parsed.detected_language == "en"
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Alice"
        assert parsed.utterances[0].start_sec == pytest.approx(5.0)
        assert parsed.utterances[1].speaker == "Bob"
        assert parsed.utterances[1].start_sec == pytest.approx(90.0)
        _assert_offset_invariants(parsed)

    def test_speaker_parenthesized_timestamp_format(self) -> None:
        raw = (
            "Jan Kowalski (00:01:10): Musimy zamknąć zakres do piątku.\n"
            "Anna Nowak [00:01:25]: Zgadzam się, przygotuję dokumentację.\n"
        )
        parsed = parse_transcript(raw)
        assert parsed.source_format == "paste"
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Jan Kowalski"
        assert parsed.utterances[0].start_sec == pytest.approx(70.0)
        assert parsed.utterances[1].speaker == "Anna Nowak"
        assert parsed.utterances[1].start_sec == pytest.approx(85.0)
        _assert_offset_invariants(parsed)

    def test_speaker_without_timestamp_and_multiline_continuation(self) -> None:
        raw = (
            "Marek: Pierwsza część wypowiedzi\n"
            "kontynuowana w kolejnej linii.\n"
            "Marek: Dodatkowe zdanie tego samego mówcy.\n"
            "Kasia: A tutaj odpowiada już inna osoba.\n"
        )
        parsed = parse_transcript(raw, source_format="paste")
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Marek"
        assert parsed.utterances[0].start_sec is None
        expected_first = "Pierwsza część wypowiedzi kontynuowana w kolejnej linii."
        assert expected_first in parsed.utterances[0].text
        assert "Dodatkowe zdanie tego samego mówcy." in parsed.utterances[0].text
        assert parsed.utterances[1].speaker == "Kasia"
        _assert_offset_invariants(parsed)

    def test_header_only_speaker_timestamp_format(self) -> None:
        raw = (
            "Jan Kowalski  00:12\n"
            "Rozpoczynamy przegląd architektury.\n\n"
            "Anna Nowak  00:25\n"
            "Mamy kilka ważnych decyzji do podjęcia.\n"
        )
        parsed = parse_transcript(raw, source_format="paste")
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Jan Kowalski"
        assert parsed.utterances[0].start_sec == pytest.approx(12.0)
        assert parsed.utterances[0].text == "Rozpoczynamy przegląd architektury."
        assert parsed.utterances[1].speaker == "Anna Nowak"
        assert parsed.utterances[1].start_sec == pytest.approx(25.0)
        _assert_offset_invariants(parsed)

    def test_speakerless_plain_paragraphs_stay_separate_and_urls_not_speakers(self) -> None:
        raw = (
            "We reviewed the production incident from yesterday.\n"
            "Logs are available at https://internal.local/logs for inspection.\n\n"
            "Note: The team agreed to postpone the migration until Monday.\n\n"
            "Finally, we scheduled a follow-up meeting for next Tuesday."
        )
        parsed = parse_transcript(raw)
        assert parsed.source_format == "paste"
        assert parsed.detected_language == "en"
        assert len(parsed.utterances) == 3
        assert all(u.speaker == "Unknown" for u in parsed.utterances)
        assert "https://internal.local/logs" in parsed.utterances[0].text
        assert parsed.utterances[1].text.startswith("Note:")
        _assert_offset_invariants(parsed)

    def test_bom_crlf_and_cp1250_bytes_input(self) -> None:
        raw_text = "\ufeff[00:00:05] Łukasz Żółć: Cześć, zaczynamy spotkanie.\r\n"
        parsed_utf8 = parse_transcript(raw_text.encode("utf-8"), filename="notes.txt")
        assert parsed_utf8.utterances[0].speaker == "Łukasz Żółć"
        assert parsed_utf8.detected_language == "pl"
        _assert_offset_invariants(parsed_utf8)

        cp1250_bytes = "[00:00:05] Piotr: Zażółć gęślą jaźń na spotkaniu.".encode("cp1250")
        parsed_cp = parse_transcript(cp1250_bytes, filename="legacy.txt")
        assert "Zażółć gęślą jaźń" in parsed_cp.utterances[0].text
        _assert_offset_invariants(parsed_cp)


# ---------------------------------------------------------------------------
# WebVTT Parser Tests (Teams & Zoom)
# ---------------------------------------------------------------------------


class TestVttParser:
    def test_teams_vtt_with_voice_tags_headers_and_notes(self) -> None:
        vtt = """\ufeffWEBVTT
Kind: captions
Language: pl

NOTE This is a multi-line comment
that must be completely ignored.

STYLE
::cue { color: white; }

00:00:01.200 --> 00:00:04.500
<v Jan Kowalski>Cześć wszystkim, zaczynamy planowanie sprintu.</v>

00:00:05.000 --> 00:00:08.100
<v Jan Kowalski>Dzisiaj musimy ustalić priorytety na ten tydzień.</v>

00:00:12.000 --> 00:00:16.400 align:start position:0%
<v.loud Anna Nowak>Dzięki Jan &amp; zespół, przejdźmy do zadań.</v>
"""
        parsed = parse_transcript(vtt, filename="teams_call.vtt")
        assert parsed.source_format == "vtt"
        assert parsed.detected_language == "pl"
        # First two Jan Kowalski cues have 0.5s gap -> merged into U001
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Jan Kowalski"
        assert parsed.utterances[0].start_sec == pytest.approx(1.2)
        assert parsed.utterances[0].end_sec == pytest.approx(8.1)
        assert "planowanie sprintu" in parsed.utterances[0].text
        assert "priorytety na ten tydzień" in parsed.utterances[0].text
        assert parsed.utterances[1].speaker == "Anna Nowak"
        assert "Jan & zespół" in parsed.utterances[1].text
        assert "NOTE" not in parsed.canonical_text
        assert "STYLE" not in parsed.canonical_text
        _assert_offset_invariants(parsed)

    def test_zoom_vtt_short_mmss_timestamps_and_sniffing(self) -> None:
        vtt = """WEBVTT

1
00:02.000 --> 00:05.500
Alice Smith: Welcome everyone to the Q3 roadmap review.

2
00:10.000 --> 00:14.250
Bob Jones: Thanks Alice, let's check the customer feedback first.
"""
        # No filename and no source_format -> auto-sniffed as "vtt"
        parsed = parse_transcript(vtt)
        assert parsed.source_format == "vtt"
        assert parsed.detected_language == "en"
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Alice Smith"
        assert parsed.utterances[0].start_sec == pytest.approx(2.0)
        assert parsed.utterances[0].end_sec == pytest.approx(5.5)
        assert parsed.utterances[1].speaker == "Bob Jones"
        assert parsed.utterances[1].start_sec == pytest.approx(10.0)
        assert parsed.utterances[1].end_sec == pytest.approx(14.25)
        _assert_offset_invariants(parsed)

    def test_vtt_multiple_voice_tags_in_single_cue(self) -> None:
        vtt = """WEBVTT

00:01:00.000 --> 00:01:05.000
<v Alice>Are we ready to ship?</v> <v Bob>Yes, all tests are green.</v>
"""
        parsed = parse_transcript(vtt, filename="overlap.vtt")
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Alice"
        assert parsed.utterances[0].text == "Are we ready to ship?"
        assert parsed.utterances[1].speaker == "Bob"
        assert parsed.utterances[1].text == "Yes, all tests are green."
        _assert_offset_invariants(parsed)


# ---------------------------------------------------------------------------
# SubRip (.srt) Parser Tests
# ---------------------------------------------------------------------------


class TestSrtParser:
    def test_srt_with_speakers_html_tags_and_sniffing(self) -> None:
        srt = """1
00:00:01,000 --> 00:00:04,500
<i>Sarah Chen:</i> Good morning everyone,
let's start the roadmap review.

2
00:00:05,500 --> 00:00:09,000
Sarah Chen: We need to finalize Q3 deliverables today.

3
00:00:14,200 --> 00:00:18,750
{\\an8}David Park: I agree, engineering capacity is tight this quarter.
"""
        # Auto-sniffed as "srt" without filename
        parsed = parse_transcript(srt)
        assert parsed.source_format == "srt"
        assert parsed.detected_language == "en"
        # Cues 1 and 2 are both Sarah Chen with 1.0s gap -> merged
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Sarah Chen"
        assert parsed.utterances[0].start_sec == pytest.approx(1.0)
        assert parsed.utterances[0].end_sec == pytest.approx(9.0)
        assert "<i>" not in parsed.utterances[0].text
        assert "finalize Q3 deliverables" in parsed.utterances[0].text
        assert parsed.utterances[1].speaker == "David Park"
        assert parsed.utterances[1].start_sec == pytest.approx(14.2)
        assert parsed.utterances[1].end_sec == pytest.approx(18.75)
        assert "{\\an8}" not in parsed.utterances[1].text
        _assert_offset_invariants(parsed)

    def test_srt_without_speakers(self) -> None:
        srt = """1
00:00:00,500 --> 00:00:02,500
Pierwsza linia napisów.

2
00:00:10,000 --> 00:00:13,000
Druga linia po dłuższej przerwie.
"""
        parsed = parse_transcript(srt, filename="captions.srt")
        assert parsed.source_format == "srt"
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Unknown"
        assert parsed.utterances[1].speaker == "Unknown"
        _assert_offset_invariants(parsed)


# ---------------------------------------------------------------------------
# Word (.docx) Parser Tests (Paragraphs & 2/3-Column Tables)
# ---------------------------------------------------------------------------


class TestDocxParser:
    def test_docx_paragraphs_and_heading_skip(self) -> None:
        def build(doc: Document) -> None:
            doc.add_heading("Sprint Planning Transcript", level=1)
            doc.add_paragraph("[00:00:10] Jan Kowalski: Zaczynamy planowanie nowego sprintu.")
            doc.add_paragraph("[00:00:20] Anna Nowak: Mamy pięć zadań o wysokim priorytecie.")

        raw_bytes = _make_docx_bytes(build)
        # Auto-sniffed via ZIP magic bytes without filename
        parsed = parse_transcript(raw_bytes)
        assert parsed.source_format == "docx"
        assert parsed.detected_language == "pl"
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Jan Kowalski"
        assert parsed.utterances[0].start_sec == pytest.approx(10.0)
        assert parsed.utterances[1].speaker == "Anna Nowak"
        assert "Sprint Planning Transcript" not in parsed.canonical_text
        _assert_offset_invariants(parsed)

    def test_docx_teams_header_body_paragraphs(self) -> None:
        def build(doc: Document) -> None:
            doc.add_paragraph("Jan Kowalski 0:12")
            doc.add_paragraph("Dzień dobry, omówmy wyniki sprzedaży.")
            doc.add_paragraph("Anna Nowak 0:25")
            doc.add_paragraph("Przychody wzrosły o piętnaście procent w tym kwartale.")

        raw_bytes = _make_docx_bytes(build)
        parsed = parse_transcript(raw_bytes, filename="teams_export.docx")
        assert parsed.source_format == "docx"
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Jan Kowalski"
        assert parsed.utterances[0].start_sec == pytest.approx(12.0)
        assert parsed.utterances[1].speaker == "Anna Nowak"
        assert parsed.utterances[1].start_sec == pytest.approx(25.0)
        _assert_offset_invariants(parsed)

    def test_docx_three_column_table_with_header(self) -> None:
        def build(doc: Document) -> None:
            doc.add_heading("Teams Meeting Export", level=1)
            table = doc.add_table(rows=4, cols=3)
            rows_data = [
                ("Timestamp", "Speaker", "Text"),
                ("00:00:05", "Jan Kowalski", "Ustalmy termin wdrożenia nowej wersji."),
                ("00:00:07", "Jan Kowalski", "Proponuję przyszły czwartek rano."),
                ("00:00:15", "Anna Nowak", "Zgoda, zespół QA potwierdził gotowość."),
            ]
            for r_idx, row_vals in enumerate(rows_data):
                for c_idx, val in enumerate(row_vals):
                    table.cell(r_idx, c_idx).text = val

        raw_bytes = _make_docx_bytes(build)
        parsed = parse_transcript(raw_bytes, filename="teams_table.docx")
        assert parsed.source_format == "docx"
        assert parsed.detected_language == "pl"
        # Header row skipped; rows 1 & 2 (gap 2s) merged into U001
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Jan Kowalski"
        assert parsed.utterances[0].start_sec == pytest.approx(5.0)
        assert "termin wdrożenia" in parsed.utterances[0].text
        assert "przyszły czwartek" in parsed.utterances[0].text
        assert parsed.utterances[1].speaker == "Anna Nowak"
        assert parsed.utterances[1].start_sec == pytest.approx(15.0)
        _assert_offset_invariants(parsed)

    def test_docx_two_column_teams_table(self) -> None:
        def build(doc: Document) -> None:
            table = doc.add_table(rows=2, cols=2)
            table.cell(0, 0).text = "Alice Smith\n00:01:05"
            table.cell(0, 1).text = "We approved the Q4 hiring budget today."
            table.cell(1, 0).text = "Bob Jones (00:01:20)"
            table.cell(1, 1).text = "Great, I will open two backend roles tomorrow."

        raw_bytes = _make_docx_bytes(build)
        parsed = parse_transcript(raw_bytes, filename="teams_2col.docx")
        assert parsed.source_format == "docx"
        assert parsed.detected_language == "en"
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Alice Smith"
        assert parsed.utterances[0].start_sec == pytest.approx(65.0)
        assert parsed.utterances[1].speaker == "Bob Jones"
        assert parsed.utterances[1].start_sec == pytest.approx(80.0)
        _assert_offset_invariants(parsed)

    def test_docx_requires_bytes(self) -> None:
        with pytest.raises(ValueError, match="bytes"):
            parse_transcript("not bytes", source_format="docx")


# ---------------------------------------------------------------------------
# Normalizer: Merging, Fillers, Code Numbering, and Offsets
# ---------------------------------------------------------------------------


class TestNormalizer:
    def test_merge_threshold_boundary_and_chaining(self) -> None:
        raw = [
            RawUtterance(speaker="Jan", text="Pierwsza część.", start_sec=10.0, end_sec=12.0),
            # Gap = 15.0 - 12.0 = 3.0s -> SHOULD merge (case-insensitive speaker)
            RawUtterance(speaker="jan", text="Druga część.", start_sec=15.0, end_sec=17.0),
            # Gap = 19.5 - 17.0 = 2.5s -> SHOULD chain-merge
            RawUtterance(speaker="Jan", text="Trzecia część.", start_sec=19.5, end_sec=21.0),
            # Gap = 24.1 - 21.0 = 3.1s -> MUST NOT merge
            RawUtterance(
                speaker="Jan",
                text="Nowa wypowiedź po pauzie.",
                start_sec=24.1,
                end_sec=26.0,
            ),
            # Different speaker at 0.0s gap -> MUST NOT merge
            RawUtterance(speaker="Anna", text="Moja odpowiedź.", start_sec=26.0, end_sec=28.0),
        ]
        parsed = normalize_utterances(raw, source_format="vtt")
        assert len(parsed.utterances) == 3
        assert parsed.utterances[0].speaker == "Jan"
        assert parsed.utterances[0].start_sec == pytest.approx(10.0)
        assert parsed.utterances[0].end_sec == pytest.approx(21.0)
        assert parsed.utterances[0].text == "Pierwsza część. Druga część. Trzecia część."
        assert parsed.utterances[1].text == "Nowa wypowiedź po pauzie."
        assert parsed.utterances[2].speaker == "Anna"
        _assert_offset_invariants(parsed)

    def test_filler_cleanup_preserves_real_words(self) -> None:
        assert (
            clean_fillers("Yyy, myślę że eee powinniśmy, uhm, wdrożyć to jutro.")
            == "Myślę że powinniśmy wdrożyć to jutro."
        )
        assert (
            clean_fillers("Hmm... umm, we should review the summary, uhm, before Friday.")
            == "We should review the summary before Friday."
        )
        # Must NOT mangle real PL/EN words or acronyms/formats
        safe_sentence = (
            "Systemy i umowa dokumentują summary, human rhythm, IEEE, ERM, "
            "format YYYY-MM-DD oraz tolerancję 10 um."
        )
        assert clean_fillers(safe_sentence) == safe_sentence

    def test_four_digit_utterance_codes_at_1000(self) -> None:
        raw = [
            RawUtterance(
                speaker=f"Speaker{i % 2}",
                text=f"Utterance number {i + 1}.",
                start_sec=float(i * 5),
                end_sec=float(i * 5 + 1),
            )
            for i in range(1002)
        ]
        parsed = normalize_utterances(raw, source_format="txt")
        assert len(parsed.utterances) == 1002
        assert parsed.utterances[0].utterance_code == "U001"
        assert parsed.utterances[998].utterance_code == "U999"
        assert parsed.utterances[999].utterance_code == "U1000"
        assert parsed.utterances[1001].utterance_code == "U1002"
        _assert_offset_invariants(parsed)

    def test_invalid_source_format_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported"):
            parse_transcript("hello", source_format="pdf")


# ---------------------------------------------------------------------------
# Offline Language Detection Tests (PL / EN / Mixed Ponglish)
# ---------------------------------------------------------------------------


class TestLanguageDetection:
    def test_polish_with_diacritics(self) -> None:
        text = (
            "Cześć wszystkim, dzisiaj omówimy plan wdrożenia na trzeci kwartał. "
            "Musimy zamknąć wymagania klienta do piątku i potwierdzić budżet z zarządem."
        )
        assert detect_language(text) == "pl"

    def test_polish_without_diacritics_ascii(self) -> None:
        text = (
            "Czesc wszystkim, musimy dzisiaj ustalic priorytety na kolejny tydzien "
            "i omowic budzet z zarzadem przed koncem miesiaca."
        )
        assert detect_language(text) == "pl"

    def test_polish_with_occasional_loanwords_stays_pl(self) -> None:
        text = (
            "Cześć wszystkim, zaczynamy planowanie sprintu. Mamy w backlogu trzy ważne zadania "
            "do zrobienia przed końcem tygodnia, w tym integrację z systemem klienta oraz testy. "
            "Czy ktoś ma jeszcze jakieś pytania albo uwagi przed przejściem do szczegółów?"
        )
        assert detect_language(text) == "pl"

    def test_pure_english(self) -> None:
        text = (
            "Welcome everyone to our quarterly product roadmap review. "
            "Today we need to finalize the release scope, assign engineering owners, "
            "and address the top customer feedback items before next Friday."
        )
        assert detect_language(text) == "en"

    def test_english_transcript_with_polish_speaker_names_stays_en(self) -> None:
        raw = (
            "[00:00:05] Łukasz Wiśniewski: Let's review our Q3 revenue targets and hiring plan.\n"
            "[00:00:15] Małgorzata Żółć: We should prioritize the enterprise onboarding workflow.\n"
        )
        parsed = parse_transcript(raw, filename="en_meeting.txt")
        assert parsed.detected_language == "en"

    def test_ponglish_code_switching_detected_as_mixed(self) -> None:
        text = (
            "Musimy zrobić refactor tego service'u before Friday, because latency on production "
            "is way too high i mamy duże ryzyko na SLA z kluczowym klientem. "
            "Let's sync jutro rano i potwierdzimy rollout plan."
        )
        assert detect_language(text) == "mixed"

    def test_ponglish_heavy_it_terminology_detected_as_mixed(self) -> None:
        text = (
            "Mamy problem z deploymentem na staging, bo pipeline failuje na integration tests. "
            "Trzeba zrobić rollback release, dodać monitoring na latency, error rate i throughput "
            "w production environment oraz zrobić root cause analysis po tym outage."
        )
        assert detect_language(text) == "mixed"

    def test_ponglish_inflected_polish_it_detected_as_mixed(self) -> None:
        text = (
            "Zaczynamy blameless postmortem po piątkowym downtime na produkcji. "
            "Po deployu release'u na stagingu error rate skoczył i zrobiliśmy rollback. "
            "Musimy spisać root cause oraz zaktualizować runbook on-call przed kolejnym rolloutem."
        )
        assert detect_language(text) == "mixed"

    def test_bilingual_meeting_detected_as_mixed(self) -> None:
        raw = (
            "[00:00:10] Jan Kowalski: Dzień dobry, dzisiaj mamy wspólne spotkanie "
            "z zespołem z Londynu.\n"
            "[00:00:20] Sarah Chen: Thanks Jan! Let's walk through the migration "
            "timeline and open risks.\n"
            "[00:00:35] Anna Nowak: Z naszej strony środowisko testowe jest już "
            "gotowe na wdrożenie.\n"
            "[00:00:48] Sarah Chen: Awesome, we will run the load tests tomorrow "
            "morning and share the metrics.\n"
        )
        parsed = parse_transcript(raw, filename="bilingual.txt")
        assert parsed.detected_language == "mixed"
        _assert_offset_invariants(parsed)


class TestParserAndNormalizerAuditFixes:
    def test_unknown_speaker_gap_limit_1_5s_and_negative_gap_guard(self) -> None:
        raw = [
            RawUtterance(speaker="Unknown", text="Pierwsza kwestia.", start_sec=0.0, end_sec=2.0),
            # Gap = 1.0s <= 1.5s -> merges
            RawUtterance(speaker="Unknown", text="Dalszy ciąg.", start_sec=3.0, end_sec=5.0),
            # Gap = 1.6s > 1.5s -> MUST NOT merge for Unknown
            RawUtterance(speaker="Unknown", text="Nowy wątek.", start_sec=6.6, end_sec=8.0),
            # Negative gap (overlapping/out-of-order) -> MUST NOT merge even for named speaker
            RawUtterance(speaker="Anna", text="Pierwsze zdanie.", start_sec=10.0, end_sec=14.0),
            RawUtterance(
                speaker="Anna",
                text="Nakładające się zdanie.",
                start_sec=13.5,
                end_sec=15.0,
            ),
        ]
        parsed = normalize_utterances(raw, source_format="vtt")
        assert len(parsed.utterances) == 4
        assert parsed.utterances[0].text == "Pierwsza kwestia. Dalszy ciąg."
        assert parsed.utterances[1].text == "Nowy wątek."
        assert parsed.utterances[2].text == "Pierwsze zdanie."
        assert parsed.utterances[3].text == "Nakładające się zdanie."
        _assert_offset_invariants(parsed)

    def test_normalizer_caps_merged_words_and_duration(self) -> None:
        # 3 segments of 100 words each with 0.5s gap -> exceeds 220 words cap after 2nd segment
        raw_words = [
            RawUtterance(
                speaker="Marek",
                text=" ".join(["słowo"] * 100),
                start_sec=float(i * 5),
                end_sec=float(i * 5 + 4.5),
            )
            for i in range(3)
        ]
        parsed_words = normalize_utterances(raw_words, source_format="vtt")
        assert len(parsed_words.utterances) == 2
        assert len(parsed_words.utterances[0].text.split()) == 200
        assert len(parsed_words.utterances[1].text.split()) == 100

        # Continuous 10s cues from same speaker with 0.5s gap -> caps merged duration at 45s
        raw_dur = [
            RawUtterance(
                speaker="Unknown",
                text=f"Segment numer {i}.",
                start_sec=float(i * 10.5),
                end_sec=float(i * 10.5 + 10.0),
            )
            for i in range(6)
        ]
        parsed_dur = normalize_utterances(raw_dur, source_format="srt")
        assert len(parsed_dur.utterances) >= 2
        for utt in parsed_dur.utterances:
            assert utt.start_sec is not None and utt.end_sec is not None
            assert (utt.end_sec - utt.start_sec) <= 45.0

    def test_polish_non_speaker_labels_stay_in_text(self) -> None:
        raw = (
            "Decyzja: Wdrażamy nową wersję w piątek.\n\n"
            "Ryzyko: Brak testów obciążeniowych przed premierą.\n\n"
            "Cel: Skrócenie czasu odpowiedzi o 30%.\n\n"
            "Wniosek: Potrzebujemy dodatkowego inżyniera.\n\n"
            "Zadanie: Sprawdzić konfigurację bazy danych.\n\n"
            "Priorytet: Stabilizacja systemu płatności.\n\n"
            "Podsumowanie: Spotkanie zakończone zgodnie z planem."
        )
        parsed = parse_transcript(raw, source_format="txt")
        assert len(parsed.utterances) == 7
        assert all(u.speaker == "Unknown" for u in parsed.utterances)
        assert parsed.utterances[0].text.startswith("Decyzja:")
        assert parsed.utterances[1].text.startswith("Ryzyko:")
        _assert_offset_invariants(parsed)

    def test_utf16_bom_le_and_be_decoded_before_cp1250(self) -> None:
        sample = "[00:00:05] Łukasz: Zażółć gęślą jaźń na spotkaniu.\n"
        for enc in ("utf-16-le", "utf-16-be"):
            bom = b"\xff\xfe" if enc == "utf-16-le" else b"\xfe\xff"
            raw_bytes = bom + sample.encode(enc)
            parsed = parse_transcript(raw_bytes, filename="notes.txt")
            assert len(parsed.utterances) == 1
            assert parsed.utterances[0].speaker == "Łukasz"
            assert "Zażółć gęślą jaźń" in parsed.utterances[0].text
            _assert_offset_invariants(parsed)

    def test_vtt_cue_id_plus_timing_without_blank_line_stops_payload(self) -> None:
        vtt = (
            "WEBVTT\n\n"
            "cue-1\n"
            "00:00:01.000 --> 00:00:03.000\n"
            "<v Anna>Pierwsza wypowiedź.</v>\n"
            "cue-2\n"
            "00:00:04.000 --> 00:00:06.000\n"
            "<v Marek>Druga wypowiedź.</v>\n"
        )
        parsed = parse_transcript(vtt, filename="no_blanks.vtt")
        assert len(parsed.utterances) == 2
        assert parsed.utterances[0].speaker == "Anna"
        assert parsed.utterances[0].text == "Pierwsza wypowiedź."
        assert "cue-2" not in parsed.utterances[0].text
        assert parsed.utterances[1].speaker == "Marek"
        assert parsed.utterances[1].text == "Druga wypowiedź."
        _assert_offset_invariants(parsed)

    def test_docx_merged_table_cells_deduplicated_by_tc(self) -> None:
        def build(doc: Document) -> None:
            table = doc.add_table(rows=3, cols=3)
            # Row 0: header
            table.cell(0, 0).text = "Timestamp"
            table.cell(0, 1).text = "Speaker"
            table.cell(0, 2).text = "Text"
            # Row 1: horizontally merged section banner across all 3 cells -> single _tc
            merged_cell = table.cell(1, 0).merge(table.cell(1, 2))
            merged_cell.text = "Section Banner"
            # Row 2: normal data row
            table.cell(2, 0).text = "00:00:10"
            table.cell(2, 1).text = "Anna"
            table.cell(2, 2).text = "Zatwierdzamy plan wdrożenia."

        raw_bytes = _make_docx_bytes(build)
        parsed = parse_transcript(raw_bytes, filename="merged_cells.docx")
        assert len(parsed.utterances) == 1
        assert parsed.utterances[0].speaker == "Anna"
        assert parsed.utterances[0].text == "Zatwierdzamy plan wdrożenia."
        assert "Section Banner" not in parsed.canonical_text
        _assert_offset_invariants(parsed)
