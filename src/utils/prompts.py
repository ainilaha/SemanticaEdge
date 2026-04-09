"""Prompt loading utilities."""

from __future__ import annotations

from pathlib import Path


def load_prompt(path: Path) -> str:
    """Load a markdown prompt from disk."""
    return path.read_text(encoding="utf-8")


def resolve_prompt_path(prompt_root: Path, stage: str, prompt_mode: str = "full") -> Path:
    """Resolve the prompt file for one stage and prompt mode."""
    if prompt_mode == "compact":
        compact_path = prompt_root / f"{stage}_compact.md"
        if compact_path.exists():
            return compact_path
    return prompt_root / f"{stage}.md"
