"""Evaluation benchmark datasets and corpus adapters for Meeting Minutes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EVAL_ROOT = Path(__file__).resolve().parent
DATASETS_DIR = EVAL_ROOT / "datasets"
MANIFEST_PATH = DATASETS_DIR / "manifest.json"

CANONICAL_ROLE_IDS: tuple[str, ...] = (
    "preset-pm",
    "preset-dev",
    "preset-em",
    "preset-sales",
    "preset-exec",
)

SUPPORTED_LANGUAGES: tuple[str, ...] = ("pl", "en", "mixed")


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    """Load the dataset manifest JSON."""
    with manifest_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_dataset(meeting_id: str, datasets_dir: Path = DATASETS_DIR) -> tuple[str, dict[str, Any]]:
    """Load transcript text and gold annotations for a given meeting_id."""
    case_dir = datasets_dir / meeting_id
    gold_path = case_dir / "gold.json"
    with gold_path.open("r", encoding="utf-8") as fh:
        gold: dict[str, Any] = json.load(fh)
    transcript_path = case_dir / gold["transcript_file"]
    transcript_text = transcript_path.read_text(encoding="utf-8")
    return transcript_text, gold


__all__ = [
    "CANONICAL_ROLE_IDS",
    "DATASETS_DIR",
    "EVAL_ROOT",
    "MANIFEST_PATH",
    "SUPPORTED_LANGUAGES",
    "load_dataset",
    "load_manifest",
]
