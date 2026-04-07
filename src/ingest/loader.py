"""Helpers for discovering and loading source documents."""

from __future__ import annotations

from pathlib import Path


SUPPORTED_EXTENSIONS = {".md", ".txt"}


def discover_documents(root: Path) -> list[Path]:
    """Return sorted text-like documents from a root directory."""
    return sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix in SUPPORTED_EXTENSIONS
    )


def read_text_document(path: Path) -> str:
    """Read a UTF-8 encoded source document."""
    return path.read_text(encoding="utf-8")
