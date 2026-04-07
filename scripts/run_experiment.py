"""CLI entrypoint for backend-specific experiment runs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backends import GPTBackend, QwenBackend
from src.pipeline import PipelineRunner
from src.utils import load_project_config


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for experiment execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["gpt", "qwen"], default=None)
    parser.add_argument("--input", type=Path, required=True, help="Path to a raw text document.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--output-root", type=Path, default=None)
    return parser


def main() -> int:
    """Run one experiment document through the configured backend pipeline."""
    args = build_parser().parse_args()
    config = load_project_config(args.config)
    backend_name = args.backend or config.backend
    output_root = args.output_root or config.output_root

    if backend_name == "qwen":
        backend = QwenBackend(
            model_name=config.model_name,
            api_key_env=config.api_key_env,
            base_url=config.base_url,
            temperature=config.temperature,
            max_retries=config.max_retries,
        )
    else:
        backend = GPTBackend(model_name=config.model_name)

    runner = PipelineRunner(backend=backend, prompt_root=config.prompt_root)
    result = runner.run_path(
        input_path=args.input,
        output_root=output_root,
        config_snapshot={
            "backend": backend_name,
            "model_name": config.model_name,
            "temperature": config.temperature,
            "max_retries": config.max_retries,
            "output_root": str(output_root),
            "data_root": str(config.data_root),
            "input": str(args.input),
            "config_path": str(args.config),
        },
    )
    print(f"units: {result.unit_count}")
    print(f"links: {result.link_count}")
    print(f"graph_validation_passed: {result.graph_validation_passed}")
    print(f"output_dir: {result.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
