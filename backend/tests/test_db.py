"""Tests for SQLite WAL initialization, schema user_version tracking, and atomic cache writes."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from backend.app.db.database import SCHEMA_VERSION, Database
from backend.app.db.repositories import MeetingRepository
from backend.app.models.schemas import Chunk, ExtractedFact, ParsedTranscript, Utterance


def _sample_parsed() -> ParsedTranscript:
    return ParsedTranscript(
        source_format="paste",
        detected_language="pl",
        canonical_text="[U001] Anna: Decyzja: wdrażamy API v2.",
        utterances=[
            Utterance(
                utterance_code="U001",
                seq_index=0,
                speaker="Anna",
                start_sec=0.0,
                end_sec=4.0,
                start_char=0,
                end_char=38,
                text="Decyzja: wdrażamy API v2.",
            )
        ],
    )


def test_init_db_sets_wal_and_user_version_once(tmp_path: Path) -> None:
    db_file = tmp_path / "summary.db"
    db = Database(db_file)
    db.init_db(seed_presets=True)

    assert db.get_schema_version() == SCHEMA_VERSION == 2

    conn = db.connect()
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        user_version = conn.execute("PRAGMA user_version;").fetchone()[0]
    finally:
        conn.close()

    assert str(journal_mode).lower() == "wal"
    assert int(foreign_keys) == 1
    assert int(user_version) == 2

    # Verify connect() itself does NOT switch journal_mode on a fresh non-WAL DB file
    raw_file = tmp_path / "plain.db"
    raw_conn = sqlite3.connect(str(raw_file))
    raw_conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    raw_conn.commit()
    raw_conn.close()

    plain_db = Database(raw_file)
    plain_conn = plain_db.connect()
    try:
        mode = plain_conn.execute("PRAGMA journal_mode;").fetchone()[0]
    finally:
        plain_conn.close()
    assert str(mode).lower() != "wal"


def test_save_chunks_is_atomic_single_transaction(tmp_path: Path) -> None:
    db = Database(tmp_path / "atomic_chunks.db")
    db.init_db(seed_presets=True)
    repo = MeetingRepository(db)
    meeting = repo.create_meeting(title="Atomic Chunks", parsed=_sample_parsed())

    original_chunks = [
        Chunk(chunk_index=0, utterance_codes=["U001"], text="Original chunk 0", token_estimate=10),
        Chunk(chunk_index=1, utterance_codes=["U001"], text="Original chunk 1", token_estimate=12),
    ]
    repo.save_chunks(meeting.id, original_chunks)
    assert [c.text for c, _ in repo.get_chunks(meeting.id)] == [
        "Original chunk 0",
        "Original chunk 1",
    ]

    # Trigger UNIQUE(meeting_id, chunk_index) failure mid-insert; original chunks must survive!
    duplicate_chunks = [
        Chunk(chunk_index=0, utterance_codes=["U001"], text="New chunk 0", token_estimate=10),
        Chunk(chunk_index=0, utterance_codes=["U001"], text="Duplicate idx", token_estimate=10),
    ]
    with pytest.raises(sqlite3.IntegrityError):
        repo.save_chunks(meeting.id, duplicate_chunks)

    restored = [c.text for c, _ in repo.get_chunks(meeting.id)]
    assert restored == ["Original chunk 0", "Original chunk 1"]


def test_save_extracted_facts_is_atomic_single_transaction(tmp_path: Path) -> None:
    db = Database(tmp_path / "atomic_facts.db")
    db.init_db(seed_presets=True)
    repo = MeetingRepository(db)
    meeting = repo.create_meeting(title="Atomic Facts", parsed=_sample_parsed())

    original_facts = [
        ExtractedFact(
            id="fact-1",
            fact_type="decision",
            content="Original decision",
            utterance_codes=["U001"],
            quote="Decyzja",
            base_global_importance=0.9,
        )
    ]
    repo.save_extracted_facts(
        meeting.id,
        original_facts,
        scope="base",
        extraction_model="qwen3:4b",
    )
    assert [f.content for f, _ in repo.get_extracted_facts(meeting.id)] == ["Original decision"]

    # Trigger PRIMARY KEY collision mid-insert; DELETE must roll back cleanly!
    colliding_facts = [
        ExtractedFact(
            id="dup-id",
            fact_type="decision",
            content="Replacement 1",
            utterance_codes=["U001"],
            base_global_importance=0.8,
        ),
        ExtractedFact(
            id="dup-id",
            fact_type="risk",
            content="Replacement 2",
            utterance_codes=["U001"],
            base_global_importance=0.7,
        ),
    ]
    with pytest.raises(sqlite3.IntegrityError):
        repo.save_extracted_facts(
            meeting.id,
            colliding_facts,
            scope="base",
            extraction_model="qwen3:8b",
        )

    restored = [f.content for f, _ in repo.get_extracted_facts(meeting.id)]
    assert restored == ["Original decision"]
    detail = repo.get_meeting(meeting.id)
    assert detail is not None
    assert detail.extraction_model == "qwen3:4b"
