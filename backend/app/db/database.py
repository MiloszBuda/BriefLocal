"""SQLite connection management, schema initialization, and embedding serialization."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 2

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meetings (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source_filename TEXT,
    source_format TEXT NOT NULL,
    detected_language TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    canonical_text TEXT NOT NULL,
    adhoc_glossary_json TEXT NOT NULL DEFAULT '[]',
    extraction_model TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS utterances (
    id TEXT PRIMARY KEY,
    meeting_id TEXT NOT NULL,
    utterance_code TEXT NOT NULL,
    seq_index INTEGER NOT NULL,
    speaker TEXT NOT NULL,
    start_sec REAL,
    end_sec REAL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    text TEXT NOT NULL,
    FOREIGN KEY (meeting_id) REFERENCES meetings(id) ON DELETE CASCADE,
    UNIQUE (meeting_id, utterance_code)
);

CREATE INDEX IF NOT EXISTS idx_utterances_meeting_seq
    ON utterances (meeting_id, seq_index);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    meeting_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    utterance_codes_json TEXT NOT NULL,
    text TEXT NOT NULL,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    embedding BLOB,
    FOREIGN KEY (meeting_id) REFERENCES meetings(id) ON DELETE CASCADE,
    UNIQUE (meeting_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_meeting
    ON chunks (meeting_id, chunk_index);

CREATE TABLE IF NOT EXISTS extracted_facts (
    id TEXT PRIMARY KEY,
    meeting_id TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'base',
    role_hash TEXT,
    fact_type TEXT NOT NULL,
    content TEXT NOT NULL,
    owner TEXT,
    deadline TEXT,
    topic_tags_json TEXT NOT NULL DEFAULT '[]',
    utterance_codes_json TEXT NOT NULL DEFAULT '[]',
    quote TEXT NOT NULL DEFAULT '',
    base_global_importance REAL NOT NULL DEFAULT 0.5,
    embedding BLOB,
    FOREIGN KEY (meeting_id) REFERENCES meetings(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_extracted_facts_lookup
    ON extracted_facts (meeting_id, scope, role_hash);

CREATE TABLE IF NOT EXISTS role_profiles (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    is_preset INTEGER NOT NULL DEFAULT 0,
    focus_topics_json TEXT NOT NULL,
    deprioritize_json TEXT NOT NULL DEFAULT '[]',
    always_include_json TEXT NOT NULL DEFAULT '["decision", "action_item"]',
    detail_level TEXT NOT NULL DEFAULT 'medium',
    max_bullets INTEGER NOT NULL DEFAULT 12,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS role_deep_scans (
    id TEXT PRIMARY KEY,
    meeting_id TEXT NOT NULL,
    role_profile_id TEXT,
    role_hash TEXT NOT NULL,
    model_name TEXT,
    extra_facts_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (meeting_id) REFERENCES meetings(id) ON DELETE CASCADE,
    FOREIGN KEY (role_profile_id) REFERENCES role_profiles(id) ON DELETE SET NULL,
    UNIQUE (meeting_id, role_hash)
);

CREATE INDEX IF NOT EXISTS idx_role_deep_scans_lookup
    ON role_deep_scans (meeting_id, role_hash);

CREATE TABLE IF NOT EXISTS glossary_terms (
    id TEXT PRIMARY KEY,
    term TEXT NOT NULL,
    expansion TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    notes TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_glossary_terms_term
    ON glossary_terms (term);

CREATE TABLE IF NOT EXISTS minutes_runs (
    id TEXT PRIMARY KEY,
    meeting_id TEXT NOT NULL,
    role_profile_id TEXT NOT NULL,
    role_name TEXT NOT NULL DEFAULT '',
    config_json TEXT NOT NULL,
    generated_minutes_json TEXT NOT NULL,
    edited_minutes_json TEXT,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (meeting_id) REFERENCES meetings(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_minutes_runs_meeting
    ON minutes_runs (meeting_id, created_at DESC);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def encode_embedding(vector: np.ndarray | Sequence[float] | None) -> bytes | None:
    """Serialize a 1D float vector to compact float32 bytes for SQLite BLOB storage."""
    if vector is None:
        return None
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return None
    return arr.tobytes()


def decode_embedding(blob: bytes | None) -> np.ndarray | None:
    """Deserialize float32 bytes from SQLite BLOB back into a writable 1D numpy array."""
    if blob is None or len(blob) == 0:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


class Database:
    """Lightweight SQLite database manager with automatic parent directory creation and WAL mode."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def connect(self) -> sqlite3.Connection:
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @contextmanager
    def session(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            if immediate:
                conn.isolation_level = None
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if immediate:
                conn.execute("COMMIT")
            else:
                conn.commit()
        except Exception:
            if immediate:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
            else:
                conn.rollback()
            raise
        finally:
            conn.close()

    def get_schema_version(self) -> int:
        """Return the current SQLite ``PRAGMA user_version``."""
        with self.session() as conn:
            row = conn.execute("PRAGMA user_version;").fetchone()
        return int(row[0]) if row is not None else 0

    def init_db(self, seed_presets: bool = True) -> None:
        """Create schema tables, configure WAL once, track ``user_version``, and seed presets."""
        with self.session() as conn:
            if str(self.db_path) != ":memory:":
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA synchronous = NORMAL;")
            conn.executescript(SCHEMA_SQL)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
        if seed_presets:
            from .seed import seed_preset_roles

            seed_preset_roles(self)
