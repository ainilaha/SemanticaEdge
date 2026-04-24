"""Tests for flattened experiment output path resolution."""

from pathlib import Path

from src.utils.output_paths import resolve_comparison_output_dir, resolve_run_output_dir


def test_resolve_run_output_dir_for_model_conditions() -> None:
    root = Path("outputs")
    assert resolve_run_output_dir(
        root,
        model_id="qwen-max",
        merge_mode="canonical",
        canonicalization_mode="full",
        prompt_mode="full",
    ) == Path("outputs/qwen-max/canonical_full")
    assert resolve_run_output_dir(
        root,
        model_id="qwen-max",
        merge_mode="canonical",
        canonicalization_mode="weak",
        prompt_mode="full",
    ) == Path("outputs/qwen-max/canonical_weak")
    assert resolve_run_output_dir(
        root,
        model_id="qwen-max",
        merge_mode="append_only",
        canonicalization_mode="full",
        prompt_mode="full",
    ) == Path("outputs/qwen-max/append_only")
    assert resolve_run_output_dir(
        root,
        model_id="qwen-max",
        merge_mode="canonical",
        canonicalization_mode="full",
        prompt_mode="compact",
    ) == Path("outputs/qwen-max/compact_prompt")


def test_resolve_comparison_output_dir() -> None:
    assert resolve_comparison_output_dir(
        Path("outputs"),
        model_id="gpt-5.2",
        comparison_name="prompt_mode_compare",
    ) == Path("outputs/gpt-5.2/comparisons/prompt_mode_compare")
