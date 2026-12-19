"""SQLite repositories for meetings, cache (chunks/facts/deep scans), roles, glossary, and runs."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np

from backend.app.models.schemas import (
    Chunk,
    ExtractedFact,
    FactScope,
    GlossaryTerm,
    GlossaryTermCreate,
    GlossaryTermUpdate,
    MeetingDetail,
    MeetingSummary,
    MinutesDocument,
    MinutesRunDetail,
    MinutesRunSummary,
    ParsedTranscript,
    PipelineConfig,
    RoleProfile,
    RoleProfileCreate,
    RoleProfileUpdate,
    Utterance,
)

from .database import Database, decode_embedding, encode_embedding
from .seed import reset_preset_roles


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parse_dt(value: str | None) -> datetime:
    if not value:
        return datetime.now(UTC)
    return datetime.fromisoformat(value)


def _new_id(prefix: str = "") -> str:
    raw = uuid.uuid4().hex
    return f"{prefix}-{raw[:12]}" if prefix else raw


class RoleRepository:
    """CRUD operations for built-in preset and custom role profiles."""

    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _row_to_role(row: sqlite3.Row) -> RoleProfile:
        return RoleProfile(
            id=row["id"],
            name=row["name"],
            is_preset=bool(row["is_preset"]),
            focus_topics=json.loads(row["focus_topics_json"]),
            deprioritize=json.loads(row["deprioritize_json"]),
            always_include=json.loads(row["always_include_json"]),
            detail_level=row["detail_level"],
            max_bullets=row["max_bullets"],
            updated_at=_parse_dt(row["updated_at"]),
        )

    def list_roles(self) -> list[RoleProfile]:
        with self.db.session() as conn:
            rows = conn.execute(
                "SELECT * FROM role_profiles ORDER BY is_preset DESC, name ASC"
            ).fetchall()
        return [self._row_to_role(row) for row in rows]

    def get_role(self, role_id: str) -> RoleProfile | None:
        with self.db.session() as conn:
            row = conn.execute(
                "SELECT * FROM role_profiles WHERE id = ?", (role_id,)
            ).fetchone()
        return self._row_to_role(row) if row else None

    def create_role(self, payload: RoleProfileCreate, role_id: str | None = None) -> RoleProfile:
        rid = role_id or _new_id("role")
        now = _utc_now_iso()
        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO role_profiles (
                    id, name, is_preset, focus_topics_json, deprioritize_json,
                    always_include_json, detail_level, max_bullets, updated_at
                ) VALUES (?, ?, 0, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    payload.name,
                    json.dumps(payload.focus_topics, ensure_ascii=False),
                    json.dumps(payload.deprioritize, ensure_ascii=False),
                    json.dumps(payload.always_include, ensure_ascii=False),
                    payload.detail_level,
                    payload.max_bullets,
                    now,
                ),
            )
        role = self.get_role(rid)
        assert role is not None
        return role

    def update_role(self, role_id: str, payload: RoleProfileUpdate) -> RoleProfile | None:
        existing = self.get_role(role_id)
        if existing is None:
            return None
        changes = {
            k: v for k, v in payload.model_dump(exclude_unset=True).items() if v is not None
        }
        updated = existing.model_copy(update=changes)
        now = _utc_now_iso()
        with self.db.session() as conn:
            conn.execute(
                """
                UPDATE role_profiles
                SET name = ?, focus_topics_json = ?, deprioritize_json = ?,
                    always_include_json = ?, detail_level = ?, max_bullets = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    updated.name,
                    json.dumps(updated.focus_topics, ensure_ascii=False),
                    json.dumps(updated.deprioritize, ensure_ascii=False),
                    json.dumps(updated.always_include, ensure_ascii=False),
                    updated.detail_level,
                    updated.max_bullets,
                    now,
                    role_id,
                ),
            )
        return self.get_role(role_id)

    def delete_role(self, role_id: str) -> bool:
        with self.db.session() as conn:
            cur = conn.execute("DELETE FROM role_profiles WHERE id = ?", (role_id,))
        return cur.rowcount > 0

    def reset_presets(self) -> list[RoleProfile]:
        reset_preset_roles(self.db)
        return self.list_roles()


class GlossaryRepository:
    """CRUD operations for global domain glossary terms."""

    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _row_to_term(row: sqlite3.Row) -> GlossaryTerm:
        return GlossaryTerm(
            id=row["id"],
            term=row["term"],
            expansion=row["expansion"],
            category=row["category"],
            notes=row["notes"],
        )

    def list_terms(self) -> list[GlossaryTerm]:
        with self.db.session() as conn:
            rows = conn.execute(
                "SELECT * FROM glossary_terms ORDER BY LOWER(term) ASC"
            ).fetchall()
        return [self._row_to_term(row) for row in rows]

    def get_term(self, term_id: str) -> GlossaryTerm | None:
        with self.db.session() as conn:
            row = conn.execute(
                "SELECT * FROM glossary_terms WHERE id = ?", (term_id,)
            ).fetchone()
        return self._row_to_term(row) if row else None

    def create_term(self, payload: GlossaryTermCreate, term_id: str | None = None) -> GlossaryTerm:
        tid = term_id or _new_id("gloss")
        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO glossary_terms (id, term, expansion, category, notes)
                VALUES (?, ?, ?, ?, ?)
                """,
                (tid, payload.term, payload.expansion, payload.category, payload.notes),
            )
        term = self.get_term(tid)
        assert term is not None
        return term

    def update_term(self, term_id: str, payload: GlossaryTermUpdate) -> GlossaryTerm | None:
        existing = self.get_term(term_id)
        if existing is None:
            return None
        changes = {
            k: v for k, v in payload.model_dump(exclude_unset=True).items() if v is not None
        }
        updated = existing.model_copy(update=changes)
        with self.db.session() as conn:
            conn.execute(
                """
                UPDATE glossary_terms
                SET term = ?, expansion = ?, category = ?, notes = ?
                WHERE id = ?
                """,
                (updated.term, updated.expansion, updated.category, updated.notes, term_id),
            )
        return self.get_term(term_id)

    def delete_term(self, term_id: str) -> bool:
        with self.db.session() as conn:
            cur = conn.execute("DELETE FROM glossary_terms WHERE id = ?", (term_id,))
        return cur.rowcount > 0


class MeetingRepository:
    """Persistence for meetings, utterances, cached chunks/facts/embeddings, and deep scans."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def create_meeting(
        self,
        *,
        title: str,
        parsed: ParsedTranscript,
        source_filename: str | None = None,
        raw_text: str | None = None,
        adhoc_glossary: Sequence[GlossaryTermCreate] | None = None,
        meeting_id: str | None = None,
    ) -> MeetingDetail:
        mid = meeting_id or _new_id("mtg")
        now = _utc_now_iso()
        adhoc_list = list(adhoc_glossary or [])
        adhoc_json = json.dumps(
            [item.model_dump() for item in adhoc_list],
            ensure_ascii=False,
        )
        stored_raw = raw_text if raw_text is not None else parsed.canonical_text

        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO meetings (
                    id, title, source_filename, source_format, detected_language,
                    raw_text, canonical_text, adhoc_glossary_json, extraction_model, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    mid,
                    title,
                    source_filename,
                    parsed.source_format,
                    parsed.detected_language,
                    stored_raw,
                    parsed.canonical_text,
                    adhoc_json,
                    now,
                ),
            )
            conn.executemany(
                """
                INSERT INTO utterances (
                    id, meeting_id, utterance_code, seq_index, speaker,
                    start_sec, end_sec, start_char, end_char, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        _new_id("utt"),
                        mid,
                        utt.utterance_code,
                        utt.seq_index,
                        utt.speaker,
                        utt.start_sec,
                        utt.end_sec,
                        utt.start_char,
                        utt.end_char,
                        utt.text,
                    )
                    for utt in parsed.utterances
                ],
            )
        detail = self.get_meeting(mid)
        assert detail is not None
        return detail

    def list_meetings(self) -> list[MeetingSummary]:
        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT
                    m.*,
                    (
                        SELECT COUNT(*) FROM utterances u WHERE u.meeting_id = m.id
                    ) AS utterance_count,
                    (SELECT COUNT(*) FROM minutes_runs r WHERE r.meeting_id = m.id) AS run_count
                FROM meetings m
                ORDER BY m.created_at DESC
                """
            ).fetchall()
        return [
            MeetingSummary(
                id=row["id"],
                title=row["title"],
                source_filename=row["source_filename"],
                source_format=row["source_format"],
                detected_language=row["detected_language"],
                utterance_count=row["utterance_count"],
                run_count=row["run_count"],
                extraction_model=row["extraction_model"],
                created_at=_parse_dt(row["created_at"]),
            )
            for row in rows
        ]

    def get_meeting(self, meeting_id: str) -> MeetingDetail | None:
        with self.db.session() as conn:
            row = conn.execute("SELECT * FROM meetings WHERE id = ?", (meeting_id,)).fetchone()
            if row is None:
                return None
            utt_rows = conn.execute(
                "SELECT * FROM utterances WHERE meeting_id = ? ORDER BY seq_index ASC",
                (meeting_id,),
            ).fetchall()
            run_rows = conn.execute(
                """
                SELECT * FROM minutes_runs
                WHERE meeting_id = ?
                ORDER BY created_at DESC
                """,
                (meeting_id,),
            ).fetchall()

        utterances = [
            Utterance(
                utterance_code=u["utterance_code"],
                seq_index=u["seq_index"],
                speaker=u["speaker"],
                start_sec=u["start_sec"],
                end_sec=u["end_sec"],
                start_char=u["start_char"],
                end_char=u["end_char"],
                text=u["text"],
            )
            for u in utt_rows
        ]
        runs = [MinutesRunRepository._row_to_summary(r) for r in run_rows]
        adhoc_raw = json.loads(row["adhoc_glossary_json"] or "[]")
        adhoc_glossary = [GlossaryTermCreate.model_validate(item) for item in adhoc_raw]

        return MeetingDetail(
            id=row["id"],
            title=row["title"],
            source_filename=row["source_filename"],
            source_format=row["source_format"],
            detected_language=row["detected_language"],
            canonical_text=row["canonical_text"],
            utterances=utterances,
            adhoc_glossary=adhoc_glossary,
            extraction_model=row["extraction_model"],
            created_at=_parse_dt(row["created_at"]),
            runs=runs,
        )

    def delete_meeting(self, meeting_id: str) -> bool:
        with self.db.session() as conn:
            cur = conn.execute("DELETE FROM meetings WHERE id = ?", (meeting_id,))
        return cur.rowcount > 0

    def set_extraction_model(self, meeting_id: str, model_name: str | None) -> None:
        with self.db.session() as conn:
            conn.execute(
                "UPDATE meetings SET extraction_model = ? WHERE id = ?",
                (model_name, meeting_id),
            )

    def save_chunks(
        self,
        meeting_id: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[np.ndarray | Sequence[float] | None] | None = None,
    ) -> None:
        """Replace cached chunks (and optional embeddings) for a meeting."""
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError("embeddings length must match chunks length")
        with self.db.session() as conn:
            conn.execute("DELETE FROM chunks WHERE meeting_id = ?", (meeting_id,))
            conn.executemany(
                """
                INSERT INTO chunks (
                    id, meeting_id, chunk_index, utterance_codes_json, text,
                    token_estimate, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        _new_id("chk"),
                        meeting_id,
                        chunk.chunk_index,
                        json.dumps(chunk.utterance_codes, ensure_ascii=False),
                        chunk.text,
                        chunk.token_estimate,
                        encode_embedding(embeddings[idx]) if embeddings is not None else None,
                    )
                    for idx, chunk in enumerate(chunks)
                ],
            )

    def get_chunks(self, meeting_id: str) -> list[tuple[Chunk, np.ndarray | None]]:
        with self.db.session() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE meeting_id = ? ORDER BY chunk_index ASC",
                (meeting_id,),
            ).fetchall()
        return [
            (
                Chunk(
                    chunk_index=row["chunk_index"],
                    utterance_codes=json.loads(row["utterance_codes_json"]),
                    text=row["text"],
                    token_estimate=row["token_estimate"],
                ),
                decode_embedding(row["embedding"]),
            )
            for row in rows
        ]

    def save_extracted_facts(
        self,
        meeting_id: str,
        facts: Sequence[ExtractedFact],
        *,
        scope: FactScope = "base",
        role_hash: str | None = None,
        embeddings: Sequence[np.ndarray | Sequence[float] | None] | None = None,
        extraction_model: str | None = None,
    ) -> None:
        """Replace cached facts for a meeting and scope (``base`` or ``role_deep_scan``)."""
        if embeddings is not None and len(embeddings) != len(facts):
            raise ValueError("embeddings length must match facts length")
        with self.db.session() as conn:
            if scope == "base":
                conn.execute(
                    "DELETE FROM extracted_facts WHERE meeting_id = ? AND scope = 'base'",
                    (meeting_id,),
                )
            else:
                conn.execute(
                    """
                    DELETE FROM extracted_facts
                    WHERE meeting_id = ? AND scope = 'role_deep_scan' AND role_hash = ?
                    """,
                    (meeting_id, role_hash),
                )

            conn.executemany(
                """
                INSERT INTO extracted_facts (
                    id, meeting_id, scope, role_hash, fact_type, content, owner, deadline,
                    topic_tags_json, utterance_codes_json, quote, base_global_importance, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        fact.id or _new_id("fact"),
                        meeting_id,
                        scope,
                        role_hash if scope == "role_deep_scan" else None,
                        fact.fact_type,
                        fact.content,
                        fact.owner,
                        fact.deadline,
                        json.dumps(fact.topic_tags, ensure_ascii=False),
                        json.dumps(fact.utterance_codes, ensure_ascii=False),
                        fact.quote,
                        float(fact.base_global_importance),
                        encode_embedding(embeddings[idx]) if embeddings is not None else None,
                    )
                    for idx, fact in enumerate(facts)
                ],
            )
            if scope == "base" and extraction_model is not None:
                conn.execute(
                    "UPDATE meetings SET extraction_model = ? WHERE id = ?",
                    (extraction_model, meeting_id),
                )

    def get_extracted_facts(
        self,
        meeting_id: str,
        *,
        scope: FactScope = "base",
        role_hash: str | None = None,
    ) -> list[tuple[ExtractedFact, np.ndarray | None]]:
        with self.db.session() as conn:
            if scope == "base":
                rows = conn.execute(
                    """
                    SELECT * FROM extracted_facts
                    WHERE meeting_id = ? AND scope = 'base'
                    ORDER BY rowid ASC
                    """,
                    (meeting_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM extracted_facts
                    WHERE meeting_id = ? AND scope = 'role_deep_scan' AND role_hash = ?
                    ORDER BY rowid ASC
                    """,
                    (meeting_id, role_hash),
                ).fetchall()

        return [
            (
                ExtractedFact(
                    id=row["id"],
                    scope=row["scope"],
                    role_hash=row["role_hash"],
                    fact_type=row["fact_type"],
                    content=row["content"],
                    owner=row["owner"],
                    deadline=row["deadline"],
                    topic_tags=json.loads(row["topic_tags_json"]),
                    utterance_codes=json.loads(row["utterance_codes_json"]),
                    quote=row["quote"],
                    base_global_importance=row["base_global_importance"],
                ),
                decode_embedding(row["embedding"]),
            )
            for row in rows
        ]

    def has_base_cache(self, meeting_id: str) -> bool:
        with self.db.session() as conn:
            row = conn.execute(
                "SELECT extraction_model FROM meetings WHERE id = ?", (meeting_id,)
            ).fetchone()
            if row is None or not row["extraction_model"]:
                return False
            cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM chunks WHERE meeting_id = ?", (meeting_id,)
            ).fetchone()
        return bool(cnt and cnt["c"] > 0)

    def clear_extraction_cache(self, meeting_id: str) -> None:
        """Clear cached chunks, extracted facts, deep scans, and extraction_model for a meeting."""
        with self.db.session() as conn:
            conn.execute("DELETE FROM chunks WHERE meeting_id = ?", (meeting_id,))
            conn.execute("DELETE FROM extracted_facts WHERE meeting_id = ?", (meeting_id,))
            conn.execute("DELETE FROM role_deep_scans WHERE meeting_id = ?", (meeting_id,))
            conn.execute(
                "UPDATE meetings SET extraction_model = NULL WHERE id = ?", (meeting_id,)
            )

    def record_role_deep_scan(
        self,
        *,
        meeting_id: str,
        role_profile_id: str | None,
        role_hash: str,
        model_name: str | None,
        extra_facts_count: int,
    ) -> None:
        now = _utc_now_iso()
        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO role_deep_scans (
                    id, meeting_id, role_profile_id, role_hash, model_name,
                    extra_facts_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(meeting_id, role_hash) DO UPDATE SET
                    role_profile_id = excluded.role_profile_id,
                    model_name = excluded.model_name,
                    extra_facts_count = excluded.extra_facts_count,
                    created_at = excluded.created_at
                """,
                (
                    _new_id("rds"),
                    meeting_id,
                    role_profile_id,
                    role_hash,
                    model_name,
                    extra_facts_count,
                    now,
                ),
            )

    def has_role_deep_scan(self, meeting_id: str, role_hash: str) -> bool:
        with self.db.session() as conn:
            row = conn.execute(
                "SELECT 1 FROM role_deep_scans WHERE meeting_id = ? AND role_hash = ?",
                (meeting_id, role_hash),
            ).fetchone()
        return row is not None


class MinutesRunRepository:
    """Persistence for generated minutes runs, user edits, and run metrics."""

    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _row_to_summary(row: sqlite3.Row) -> MinutesRunSummary:
        config_data = json.loads(row["config_json"] or "{}")
        return MinutesRunSummary(
            id=row["id"],
            meeting_id=row["meeting_id"],
            role_profile_id=row["role_profile_id"],
            role_name=row["role_name"] or "",
            mode=config_data.get("mode", "pipeline"),
            model_name=config_data.get("model_name") or config_data.get("model_profile"),
            has_edits=row["edited_minutes_json"] is not None,
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
        )

    @staticmethod
    def _row_to_detail(row: sqlite3.Row) -> MinutesRunDetail:
        config = PipelineConfig.model_validate_json(row["config_json"])
        generated = MinutesDocument.model_validate_json(row["generated_minutes_json"])
        edited = (
            MinutesDocument.model_validate_json(row["edited_minutes_json"])
            if row["edited_minutes_json"]
            else None
        )
        metrics = json.loads(row["metrics_json"] or "{}")
        return MinutesRunDetail(
            id=row["id"],
            meeting_id=row["meeting_id"],
            role_profile_id=row["role_profile_id"],
            role_name=row["role_name"] or generated.role_name,
            config=config,
            generated_minutes=generated,
            edited_minutes=edited,
            metrics=metrics,
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
        )

    def create_run(
        self,
        *,
        meeting_id: str,
        role_profile_id: str,
        role_name: str,
        config: PipelineConfig,
        generated_minutes: MinutesDocument,
        metrics: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> MinutesRunDetail:
        rid = run_id or _new_id("run")
        now = _utc_now_iso()
        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO minutes_runs (
                    id, meeting_id, role_profile_id, role_name, config_json,
                    generated_minutes_json, edited_minutes_json, metrics_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
                """,
                (
                    rid,
                    meeting_id,
                    role_profile_id,
                    role_name,
                    config.model_dump_json(),
                    generated_minutes.model_dump_json(),
                    json.dumps(metrics or {}, ensure_ascii=False),
                    now,
                    now,
                ),
            )
        detail = self.get_run(rid)
        assert detail is not None
        return detail

    def get_run(self, run_id: str) -> MinutesRunDetail | None:
        with self.db.session() as conn:
            row = conn.execute(
                "SELECT * FROM minutes_runs WHERE id = ?", (run_id,)
            ).fetchone()
        return self._row_to_detail(row) if row else None

    def list_runs_for_meeting(self, meeting_id: str) -> list[MinutesRunSummary]:
        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT * FROM minutes_runs
                WHERE meeting_id = ?
                ORDER BY created_at DESC
                """,
                (meeting_id,),
            ).fetchall()
        return [self._row_to_summary(row) for row in rows]

    def save_edited_minutes(
        self, run_id: str, edited_minutes: MinutesDocument
    ) -> MinutesRunDetail | None:
        now = _utc_now_iso()
        with self.db.session() as conn:
            cur = conn.execute(
                """
                UPDATE minutes_runs
                SET edited_minutes_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (edited_minutes.model_dump_json(), now, run_id),
            )
            if cur.rowcount == 0:
                return None
        return self.get_run(run_id)

    def clear_edited_minutes(self, run_id: str) -> MinutesRunDetail | None:
        now = _utc_now_iso()
        with self.db.session() as conn:
            cur = conn.execute(
                """
                UPDATE minutes_runs
                SET edited_minutes_json = NULL, updated_at = ?
                WHERE id = ?
                """,
                (now, run_id),
            )
            if cur.rowcount == 0:
                return None
        return self.get_run(run_id)

    def delete_run(self, run_id: str) -> bool:
        with self.db.session() as conn:
            cur = conn.execute("DELETE FROM minutes_runs WHERE id = ?", (run_id,))
        return cur.rowcount > 0


class AppSettingsRepository:
    """Key-value persistence for runtime application settings (e.g. hardware_override)."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def get(self, key: str, default: str | None = None) -> str | None:
        with self.db.session() as conn:
            row = conn.execute(
                "SELECT value FROM app_settings WHERE key = ?",
                (key,),
            ).fetchone()
        return str(row["value"]) if row is not None else default

    def set(self, key: str, value: str) -> None:
        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value)
                VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    def delete(self, key: str) -> bool:
        with self.db.session() as conn:
            cur = conn.execute("DELETE FROM app_settings WHERE key = ?", (key,))
        return cur.rowcount > 0
