"""Comparison utilities for backend outputs."""

from __future__ import annotations

from pathlib import Path


def compare_backend_outputs(gpt_dir: Path, qwen_dir: Path) -> dict[str, str]:
    """Return a minimal comparison summary for two backend output directories."""
    return {
        "gpt_output_dir": str(gpt_dir),
        "qwen_output_dir": str(qwen_dir),
        "status": "placeholder",
    }
