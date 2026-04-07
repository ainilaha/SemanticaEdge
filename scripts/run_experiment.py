"""CLI entrypoint for backend-specific experiment runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.backends import GPTBackend, QwenBackend
from src.pipeline import PipelineRunner
from src.schemas import DocumentRecord


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for experiment execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["gpt", "qwen"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    return parser


def main() -> int:
    """Run a placeholder backend experiment."""
    args = build_parser().parse_args()
    backend = GPTBackend("gpt-placeholder") if args.backend == "gpt" else QwenBackend("qwen-placeholder")
    runner = PipelineRunner(backend=backend, prompt_root=Path("src/prompts"))
    document = DocumentRecord(document_id="placeholder", title="Placeholder", units=[], links=[])
    runner.run_document(document=document, output_root=args.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
