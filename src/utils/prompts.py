"""Prompt loading utilities."""

from __future__ import annotations

from pathlib import Path


def load_prompt(path: Path) -> str:
    """Load a markdown prompt from disk."""
    return path.read_text(encoding="utf-8")
