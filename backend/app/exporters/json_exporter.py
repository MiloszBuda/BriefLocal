"""Pretty UTF-8 JSON exporter for personalized meeting minutes."""

from __future__ import annotations

import json
from typing import Any

from backend.app.models.schemas import MinutesDocument


def export_json(doc: MinutesDocument, metrics: dict[str, Any] | None = None) -> str:
    """Serialize a ``MinutesDocument`` (and optional run metrics) to pretty UTF-8 JSON."""
    payload: dict[str, Any] = doc.model_dump(mode="json")
    if metrics is not None:
        payload["metrics"] = metrics
    return json.dumps(payload, indent=2, ensure_ascii=False)
