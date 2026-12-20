"""Validation tests for the 8 benchmark datasets and the AMI Meeting Corpus adapter."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from eval import (
    CANONICAL_ROLE_IDS,
    DATASETS_DIR,
    MANIFEST_PATH,
    SUPPORTED_LANGUAGES,
    load_dataset,
    load_manifest,
)
from eval.adapters.ami import (
    convert_ami_meeting,
    import_ami_directory,
    load_ami_meeting,
    parse_ami_summary,
    parse_ami_transcript,
)
from eval.adapters.ami import main as ami_cli_main

EXPECTED_MEETING_IDS = [
    "01_pl_sprint_planning",
    "02_ponglish_arch_review",
    "03_en_product_roadmap",
    "04_pl_sales_discovery",
    "05_ponglish_incident_postmortem",
    "06_pl_long_quarterly_sync",
    "07_en_executive_budget",
    "08_pl_q1_novatech_planning",
]

REQUIRED_GOLD_KEYS = {
    "meeting_id",
    "title",
    "language",
    "transcript_file",
    "glossary_terms",
    "gold_decisions",
    "gold_action_items",
    "gold_risks",
    "role_gold",
}

FIXTURES_AMI_DIR = Path(__file__).resolve().parent / "fixtures" / "ami"


def _assert_valid_gold_schema(gold: dict, *, require_non_empty_glossary: bool = True) -> None:
    """Assert that a gold dict strictly matches the canonical gold.json schema."""
    assert set(gold.keys()) == REQUIRED_GOLD_KEYS
    assert isinstance(gold["meeting_id"], str) and gold["meeting_id"].strip()
    assert isinstance(gold["title"], str) and gold["title"].strip()
    assert gold["language"] in SUPPORTED_LANGUAGES
    assert isinstance(gold["transcript_file"], str) and gold["transcript_file"].strip()

    assert isinstance(gold["glossary_terms"], list)
    if require_non_empty_glossary:
        assert len(gold["glossary_terms"]) >= 3
    for term_entry in gold["glossary_terms"]:
        assert set(term_entry.keys()) == {"term", "expansion"}
        assert isinstance(term_entry["term"], str) and term_entry["term"].strip()
        assert isinstance(term_entry["expansion"], str) and term_entry["expansion"].strip()

    assert isinstance(gold["gold_decisions"], list) and len(gold["gold_decisions"]) >= 1
    dec_ids: set[str] = set()
    for dec in gold["gold_decisions"]:
        assert set(dec.keys()) == {"id", "text", "keywords", "speaker"}
        assert re.match(r"^D\d+$", dec["id"])
        assert dec["id"] not in dec_ids
        dec_ids.add(dec["id"])
        assert isinstance(dec["text"], str) and dec["text"].strip()
        assert isinstance(dec["keywords"], list) and len(dec["keywords"]) >= 1
        assert all(isinstance(k, str) and k.strip() for k in dec["keywords"])
        assert isinstance(dec["speaker"], str) and dec["speaker"].strip()

    assert isinstance(gold["gold_action_items"], list) and len(gold["gold_action_items"]) >= 1
    act_ids: set[str] = set()
    for act in gold["gold_action_items"]:
        assert set(act.keys()) == {"id", "owner", "task", "deadline", "keywords"}
        assert re.match(r"^A\d+$", act["id"])
        assert act["id"] not in act_ids
        act_ids.add(act["id"])
        assert isinstance(act["owner"], str) and act["owner"].strip()
        assert isinstance(act["task"], str) and act["task"].strip()
        assert act["deadline"] is None or (
            isinstance(act["deadline"], str) and act["deadline"].strip()
        )
        assert isinstance(act["keywords"], list) and len(act["keywords"]) >= 1
        assert all(isinstance(k, str) and k.strip() for k in act["keywords"])

    assert isinstance(gold["gold_risks"], list) and len(gold["gold_risks"]) >= 1
    risk_ids: set[str] = set()
    for risk in gold["gold_risks"]:
        assert set(risk.keys()) == {"id", "text", "keywords"}
        assert re.match(r"^R\d+$", risk["id"])
        assert risk["id"] not in risk_ids
        risk_ids.add(risk["id"])
        assert isinstance(risk["text"], str) and risk["text"].strip()
        assert isinstance(risk["keywords"], list) and len(risk["keywords"]) >= 1
        assert all(isinstance(k, str) and k.strip() for k in risk["keywords"])

    assert isinstance(gold["role_gold"], dict) and len(gold["role_gold"]) >= 3
    for role_id, role_spec in gold["role_gold"].items():
        assert role_id in CANONICAL_ROLE_IDS, f"Unknown role_id: {role_id}"
        assert set(role_spec.keys()) == {"must_surface", "low_priority"}
        assert isinstance(role_spec["must_surface"], list) and len(role_spec["must_surface"]) >= 1
        assert isinstance(role_spec["low_priority"], list) and len(role_spec["low_priority"]) >= 1
        assert all(isinstance(s, str) and s.strip() for s in role_spec["must_surface"])
        assert all(isinstance(s, str) and s.strip() for s in role_spec["low_priority"])


def test_manifest_lists_all_eight_datasets() -> None:
    assert MANIFEST_PATH.is_file()
    manifest = load_manifest()
    assert manifest["canonical_roles"] == list(CANONICAL_ROLE_IDS)
    datasets = manifest["datasets"]
    assert [d["meeting_id"] for d in datasets] == EXPECTED_MEETING_IDS

    # Ensure all 5 canonical roles are covered across the benchmark suite
    covered_roles = {role for d in datasets for role in d["roles"]}
    assert covered_roles == set(CANONICAL_ROLE_IDS)

    # Ensure all 3 languages (pl, en, mixed) and all 3 formats (vtt, srt, txt) are represented
    assert {d["language"] for d in datasets} == set(SUPPORTED_LANGUAGES)
    assert {d["format"] for d in datasets} == {"vtt", "srt", "txt"}


@pytest.mark.parametrize("meeting_id", EXPECTED_MEETING_IDS)
def test_dataset_exists_and_matches_schema(meeting_id: str) -> None:
    manifest = load_manifest()
    entry = next(d for d in manifest["datasets"] if d["meeting_id"] == meeting_id)

    transcript_path = DATASETS_DIR / entry["transcript_path"]
    gold_path = DATASETS_DIR / entry["gold_path"]
    assert transcript_path.is_file(), f"Missing transcript: {transcript_path}"
    assert gold_path.is_file(), f"Missing gold.json: {gold_path}"

    transcript_text, gold = load_dataset(meeting_id)
    assert transcript_text.strip(), f"Empty transcript for {meeting_id}"
    assert gold["meeting_id"] == meeting_id
    assert gold["language"] == entry["language"]
    assert gold["transcript_file"] == transcript_path.name
    assert set(gold["role_gold"].keys()) == set(entry["roles"])

    _assert_valid_gold_schema(gold, require_non_empty_glossary=True)

    # Format-specific structural checks
    if entry["format"] == "vtt":
        assert transcript_text.startswith("WEBVTT")
        assert "<v " in transcript_text
        assert " --> " in transcript_text
    elif entry["format"] == "srt":
        srt_pattern = r"^\d+\r?\n\d{2}:\d{2}:\d{2},\d{3}\s+-->\s+\d{2}:\d{2}:\d{2},\d{3}"
        assert re.search(srt_pattern, transcript_text, re.MULTILINE)
    else:
        lines = [line for line in transcript_text.splitlines() if line.strip()]
        assert len(lines) >= 20
        assert all(":" in line for line in lines)


@pytest.mark.parametrize("meeting_id", EXPECTED_MEETING_IDS)
def test_gold_keywords_grounded_in_transcript(meeting_id: str) -> None:
    transcript_text, gold = load_dataset(meeting_id)
    low_transcript = transcript_text.lower()

    for collection_key in ("gold_decisions", "gold_action_items", "gold_risks"):
        for item in gold[collection_key]:
            matched = sum(1 for kw in item["keywords"] if kw.lower() in low_transcript)
            assert matched >= 1, (
                f"{meeting_id} {collection_key}/{item['id']} has no keyword grounded in "
                f"transcript: {item['keywords']}"
            )


def test_long_quarterly_sync_length_and_utterances() -> None:
    transcript_text, gold = load_dataset("06_pl_long_quarterly_sync")
    lines = [line.strip() for line in transcript_text.splitlines() if line.strip()]
    spoken_words = sum(
        len(re.sub(r"^\[\d{2}:\d{2}:\d{2}\]\s*[^:]+:\s*", "", line).split())
        for line in lines
    )

    assert len(lines) >= 80, f"Expected >= 80 utterances, got {len(lines)}"
    assert spoken_words >= 3000, f"Expected >= 3000 spoken words, got {spoken_words}"
    assert len(gold["gold_decisions"]) >= 6
    assert len(gold["gold_action_items"]) >= 6
    assert len(gold["gold_risks"]) >= 5


def test_ami_adapter_xml_words_and_abssumm(tmp_path: Path) -> None:
    ami_dir = FIXTURES_AMI_DIR / "ES2002a"
    utterances = parse_ami_transcript(ami_dir)
    assert len(utterances) == 3
    assert utterances[0].speaker == "Speaker A"
    assert "twelve euros." in utterances[0].text
    assert utterances[1].speaker == "Speaker B"
    assert "rubber buttons." in utterances[1].text
    assert utterances[2].speaker == "Speaker A"
    assert "let's drop voice recognition" in utterances[2].text

    out_dir = tmp_path / "ES2002a"
    gold = convert_ami_meeting(ami_dir, out_dir)
    _assert_valid_gold_schema(gold, require_non_empty_glossary=False)
    assert gold["meeting_id"] == "ES2002a"
    assert len(gold["gold_decisions"]) == 1
    assert len(gold["gold_action_items"]) == 2
    assert gold["gold_action_items"][0]["owner"] == "Industrial Designer"
    assert gold["gold_action_items"][0]["deadline"] == "before the next meeting"
    assert gold["gold_action_items"][1]["owner"] == "Project Manager"
    assert gold["gold_action_items"][1]["deadline"] == "by Friday"
    assert len(gold["gold_risks"]) == 1

    assert (out_dir / "transcript.txt").is_file()
    assert (out_dir / "gold.json").is_file()
    written_gold = json.loads((out_dir / "gold.json").read_text(encoding="utf-8"))
    assert written_gold == gold


def test_ami_adapter_json_and_txt_formats(tmp_path: Path) -> None:
    # JSON format
    json_src = FIXTURES_AMI_DIR / "IS1001b.json"
    transcript_json, gold_json = load_ami_meeting(json_src)
    assert "[00:00:00] PM:" in transcript_json
    assert "scroll wheel" in transcript_json
    _assert_valid_gold_schema(gold_json, require_non_empty_glossary=False)
    assert gold_json["meeting_id"] == "IS1001b"
    assert len(gold_json["glossary_terms"]) == 2
    assert gold_json["gold_action_items"][0]["deadline"] == "by Tuesday"

    # TXT transcript + sectioned TXT summary format
    txt_dir = FIXTURES_AMI_DIR / "TS3003a"
    transcript_txt, gold_txt = load_ami_meeting(txt_dir)
    assert "[00:00:00] Speaker A:" in transcript_txt
    assert "locator beep" in transcript_txt
    _assert_valid_gold_schema(gold_txt, require_non_empty_glossary=False)
    assert len(gold_txt["gold_decisions"]) == 2
    assert len(gold_txt["gold_action_items"]) == 1
    assert gold_txt["gold_action_items"][0]["owner"] == "Marketing Expert"
    assert len(gold_txt["gold_risks"]) == 1

    # Direct summary parsing check
    summary_only = parse_ami_summary(txt_dir / "TS3003a.summary.txt", meeting_id="TS3003a")
    assert summary_only["gold_decisions"] == gold_txt["gold_decisions"]


def test_ami_adapter_batch_import_and_cli(tmp_path: Path) -> None:
    batch_out = tmp_path / "ami_imported"
    imported = import_ami_directory(FIXTURES_AMI_DIR, batch_out)
    assert len(imported) == 3
    assert {g["meeting_id"] for g in imported} == {"ES2002a", "IS1001b", "TS3003a"}
    manifest = json.loads((batch_out / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["datasets"]) == 3

    cli_out = tmp_path / "cli_single"
    exit_code = ami_cli_main(
        ["--input", str(FIXTURES_AMI_DIR / "ES2002a"), "--output", str(cli_out)]
    )
    assert exit_code == 0
    assert (cli_out / "transcript.txt").is_file()
    assert (cli_out / "gold.json").is_file()
