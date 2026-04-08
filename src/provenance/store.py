"""Persistent provenance storage for canonical substrate updates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.utils.files import ensure_directory, write_json


def load_provenance_records(path: Path) -> list[dict[str, Any]]:
    """Load stored provenance records or return an empty record list."""
    if not path.exists():
        ensure_directory(path.parent)
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    return records if isinstance(records, list) else []


def save_provenance_records(path: Path, records: list[dict[str, Any]]) -> None:
    """Persist provenance records with deterministic JSON formatting."""
    write_json(path, {"records": records})


def next_provenance_id(records: list[dict[str, Any]]) -> str:
    """Allocate the next stable provenance record identifier."""
    max_index = 0
    for record in records:
        record_id = record.get("provenance_id")
        if isinstance(record_id, str) and record_id.startswith("p"):
            suffix = record_id[1:]
            if suffix.isdigit():
                max_index = max(max_index, int(suffix))
    return f"p{max_index + 1}"
