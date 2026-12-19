"""Built-in preset role definitions, seeding, reset helper, and deterministic role_hash."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

from backend.app.models.schemas import RoleProfile

from .database import Database

PRESET_ROLES: tuple[RoleProfile, ...] = (
    RoleProfile(
        id="preset-pm",
        name="Product Manager",
        is_preset=True,
        focus_topics=[
            "roadmapa",
            "priorytety",
            "wymagania użytkownika",
            "scope",
            "terminy wydań",
            "feedback klientów",
        ],
        deprioritize=[
            "niskopoziomowe szczegóły kodu",
            "konfiguracja CI/CD",
        ],
        always_include=["decision", "action_item", "risk"],
        detail_level="medium",
        max_bullets=14,
    ),
    RoleProfile(
        id="preset-dev",
        name="Software Developer",
        is_preset=True,
        focus_topics=[
            "architektura",
            "API",
            "dług techniczny",
            "bugi",
            "wymagania techniczne",
            "środowiska i deployment",
            "estymacje",
        ],
        deprioritize=[
            "szczegóły sprzedażowe",
            "szczegóły budżetowe",
        ],
        always_include=["decision", "action_item", "risk"],
        detail_level="high",
        max_bullets=14,
    ),
    RoleProfile(
        id="preset-em",
        name="Engineering Manager",
        is_preset=True,
        focus_topics=[
            "zasoby i staffing",
            "ryzyka dostaw",
            "zależności między zespołami",
            "velocity",
            "blokery",
            "procesy i terminy",
        ],
        deprioritize=[
            "mikroszczegóły implementacyjne",
        ],
        always_include=["decision", "action_item", "risk"],
        detail_level="medium",
        max_bullets=12,
    ),
    RoleProfile(
        id="preset-sales",
        name="Sprzedaż / Account Manager",
        is_preset=True,
        focus_topics=[
            "wymagania klienta",
            "budżet",
            "terminy wdrożenia",
            "obiekcje",
            "konkurencja",
            "upsell",
            "ustalenia kontraktowe",
        ],
        deprioritize=[
            "wewnętrzny refactoring",
            "dług techniczny",
        ],
        always_include=["decision", "action_item"],
        detail_level="medium",
        max_bullets=12,
    ),
    RoleProfile(
        id="preset-exec",
        name="Zarząd / Executive",
        is_preset=True,
        focus_topics=[
            "cele strategiczne",
            "budżet i ROI",
            "kluczowe ryzyka biznesowe",
            "główne kamienie milowe",
            "decyzje wysokiego poziomu",
        ],
        deprioritize=[
            "szczegóły techniczne",
            "operacyjne detale zadań",
        ],
        always_include=["decision", "risk"],
        detail_level="low",
        max_bullets=10,
    ),
)

PRESET_ROLE_IDS: frozenset[str] = frozenset(role.id for role in PRESET_ROLES)


def compute_role_hash(role: RoleProfile) -> str:
    """Compute a deterministic cache key for Role Deep Scan based on a role's semantic profile."""
    payload = {
        "name": role.name.strip().lower(),
        "focus_topics": sorted(
            {topic.strip().lower() for topic in role.focus_topics if topic.strip()}
        ),
        "deprioritize": sorted(
            {topic.strip().lower() for topic in role.deprioritize if topic.strip()}
        ),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def seed_preset_roles(db: Database, *, overwrite: bool = False) -> list[RoleProfile]:
    """Insert missing preset roles (or restore all presets to defaults when ``overwrite=True``)."""
    now = datetime.now(UTC).isoformat()
    sql = (
        """
        INSERT INTO role_profiles (
            id, name, is_preset, focus_topics_json, deprioritize_json,
            always_include_json, detail_level, max_bullets, updated_at
        ) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            name = excluded.name,
            is_preset = 1,
            focus_topics_json = excluded.focus_topics_json,
            deprioritize_json = excluded.deprioritize_json,
            always_include_json = excluded.always_include_json,
            detail_level = excluded.detail_level,
            max_bullets = excluded.max_bullets,
            updated_at = excluded.updated_at
        """
        if overwrite
        else """
        INSERT OR IGNORE INTO role_profiles (
            id, name, is_preset, focus_topics_json, deprioritize_json,
            always_include_json, detail_level, max_bullets, updated_at
        ) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?)
        """
    )

    with db.session() as conn:
        for role in PRESET_ROLES:
            conn.execute(
                sql,
                (
                    role.id,
                    role.name,
                    json.dumps(role.focus_topics, ensure_ascii=False),
                    json.dumps(role.deprioritize, ensure_ascii=False),
                    json.dumps(role.always_include, ensure_ascii=False),
                    role.detail_level,
                    role.max_bullets,
                    now,
                ),
            )
    return list(PRESET_ROLES)


def reset_preset_roles(db: Database) -> list[RoleProfile]:
    """Restore the 5 built-in preset roles to factory defaults without deleting custom roles."""
    return seed_preset_roles(db, overwrite=True)
