"""CLI entrypoint for semantic graph visualization."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for graph visualization."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Path to a serialized graph artifact.")
    return parser


def main() -> int:
    """Validate CLI wiring for future visualization logic."""
    build_parser().parse_args()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
