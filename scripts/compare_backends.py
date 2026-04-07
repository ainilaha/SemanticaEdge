"""CLI entrypoint for GPT vs Qwen output comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.evaluation import compare_backend_outputs


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for backend comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpt-dir", type=Path, default=Path("outputs/gpt"))
    parser.add_argument("--qwen-dir", type=Path, default=Path("outputs/qwen"))
    return parser


def main() -> int:
    """Execute a placeholder comparison between backend output directories."""
    args = build_parser().parse_args()
    compare_backend_outputs(args.gpt_dir, args.qwen_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
