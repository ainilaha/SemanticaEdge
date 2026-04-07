"""CLI entrypoint for raw document ingestion."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.ingest import discover_documents


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for ingestion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Directory containing raw documents.")
    return parser


def main() -> int:
    """Run document discovery and report the number of inputs."""
    args = build_parser().parse_args()
    documents = discover_documents(args.input)
    return 0 if documents is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
