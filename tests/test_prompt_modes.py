"""Tests for prompt mode helpers."""

from pathlib import Path

from src.utils.prompts import resolve_prompt_path


def test_resolve_prompt_path_prefers_compact_variant() -> None:
    prompt_path = resolve_prompt_path(Path("src/prompts"), "extract_units", "compact")
    assert prompt_path.name == "extract_units_compact.md"


def test_resolve_prompt_path_falls_back_to_full_prompt() -> None:
    prompt_path = resolve_prompt_path(Path("src/prompts"), "write_wiki", "compact")
    assert prompt_path.name == "write_wiki.md"
