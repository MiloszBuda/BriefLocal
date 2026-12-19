"""Shared pytest configuration and markers for backend tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from backend.app.db import Database


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "live_ollama: end-to-end smoke test requiring a running local Ollama server "
        "(enabled only when RUN_LIVE_OLLAMA=1)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("RUN_LIVE_OLLAMA") == "1":
        return
    skip_live = pytest.mark.skip(
        reason="Skipped by default; set RUN_LIVE_OLLAMA=1 to run live local Ollama tests."
    )
    for item in items:
        if "live_ollama" in item.keywords:
            item.add_marker(skip_live)


@pytest.fixture()
def temp_db(tmp_path: Path) -> Database:
    """Provide a fresh initialized SQLite database with the 5 preset roles seeded."""
    db = Database(tmp_path / "summary_test.db")
    db.init_db(seed_presets=True)
    return db
