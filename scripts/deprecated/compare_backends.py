"""CLI entrypoint for GPT vs Qwen output comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.evaluation import compare_backend_outputs
from src.utils.output_paths import legacy_run_output_dir_candidates


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for backend comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpt-dir", type=Path, default=Path("outputs/gpt-5.2/canonical_full"))
    parser.add_argument("--qwen-dir", type=Path, default=Path("outputs/qwen-max/canonical_full"))
    return parser


def main() -> int:
    """Execute a placeholder comparison between backend output directories."""
    args = build_parser().parse_args()
    gpt_dir = _resolve_comparison_input_dir(args.gpt_dir, backend="gpt")
    qwen_dir = _resolve_comparison_input_dir(args.qwen_dir, backend="qwen")
    compare_backend_outputs(gpt_dir, qwen_dir)
    return 0


def _resolve_comparison_input_dir(path: Path, *, backend: str) -> Path:
    """Resolve a comparison input directory with a fallback to legacy layouts."""
    if path.exists():
        return path
    project_output_root = Path("outputs")
    spec = None
    if path in {
        Path(f"outputs/{backend}/canonical_full"),
        Path("outputs/gpt-5.2/canonical_full") if backend == "gpt" else Path("outputs/qwen-max/canonical_full"),
    }:
        spec = {
            "merge_mode": "canonical",
            "canonicalization_mode": "full",
            "prompt_mode": "full",
        }
    if spec is None:
        return path
    for candidate in legacy_run_output_dir_candidates(project_output_root, backend=backend, **spec):
        if candidate.exists():
            print(f"warning: using legacy comparison input path {candidate} for missing {path}")
            return candidate
    return path


if __name__ == "__main__":
    raise SystemExit(main())
