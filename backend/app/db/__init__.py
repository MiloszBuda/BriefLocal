"""SQLite database access layer, repositories, and preset role seeding."""

from .database import Database, decode_embedding, encode_embedding
from .repositories import (
    AppSettingsRepository,
    GlossaryRepository,
    MeetingRepository,
    MinutesRunRepository,
    RoleRepository,
)
from .seed import (
    PRESET_ROLE_IDS,
    PRESET_ROLES,
    compute_role_hash,
    reset_preset_roles,
    seed_preset_roles,
)

__all__ = [
    "AppSettingsRepository",
    "Database",
    "GlossaryRepository",
    "MeetingRepository",
    "MinutesRunRepository",
    "PRESET_ROLES",
    "PRESET_ROLE_IDS",
    "RoleRepository",
    "compute_role_hash",
    "decode_embedding",
    "encode_embedding",
    "reset_preset_roles",
    "seed_preset_roles",
]
