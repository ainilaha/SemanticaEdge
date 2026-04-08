"""CLI entrypoint for backend-specific experiment runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backends import GPTBackend, QwenBackend
from src.pipeline import PipelineRunResult, PipelineRunner
from src.utils import load_project_config
from src.utils.files import ensure_directory, write_json


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for experiment execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["gpt", "qwen"], default=None)
    parser.add_argument("--input", type=Path, help="Path to a raw text document.")
    parser.add_argument("--all-samples", action="store_true", help="Run all sample documents under the configured data root.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--output-root", type=Path, default=None)
    return parser


def main() -> int:
    """Run one or more experiment documents through the configured backend pipeline."""
    args = build_parser().parse_args()
    config = load_project_config(args.config)
    backend_name = args.backend or config.backend
    output_root = args.output_root or config.output_root

    if not args.all_samples and args.input is None:
        raise SystemExit("Provide --input or use --all-samples.")

    if backend_name == "qwen":
        backend = QwenBackend(
            model_name=config.model_name,
            api_key_env=config.api_key_env,
            base_url=config.base_url,
            temperature=config.temperature,
            max_retries=config.max_retries,
            timeout_seconds=config.timeout_seconds,
        )
    else:
        backend = GPTBackend(model_name=config.model_name)

    runner = PipelineRunner(backend=backend, prompt_root=config.prompt_root)
    input_paths = _resolve_input_paths(args.input, config.data_root, args.all_samples)

    results: list[dict[str, object]] = []
    had_failures = False
    for input_path in input_paths:
        try:
            result = runner.run_path(
                input_path=input_path,
                output_root=output_root,
                config_snapshot={
                    "backend": backend_name,
                    "model_name": config.model_name,
                    "temperature": config.temperature,
                    "max_retries": config.max_retries,
                    "timeout_seconds": config.timeout_seconds,
                    "output_root": str(output_root),
                    "data_root": str(config.data_root),
                    "input": str(input_path),
                    "config_path": str(args.config),
                },
            )
            result_dict = _result_to_dict(result)
            _print_result(result_dict)
        except Exception as exc:
            had_failures = True
            result_dict = _failure_result(input_path, output_root / backend_name / input_path.stem, str(exc))
            _print_result(result_dict)
        results.append(result_dict)

    summary = {
        "backend": backend_name,
        "model_name": config.model_name,
        "document_count": len(results),
        "timeout_seconds": config.timeout_seconds,
        "documents": results,
    }
    summary_path = ensure_directory(output_root / backend_name) / "summary.json"
    write_json(summary_path, summary)
    print(f"summary_json: {summary_path}")
    return 1 if had_failures else 0


def _resolve_input_paths(input_path: Path | None, data_root: Path, all_samples: bool) -> list[Path]:
    """Resolve one or many input paths for the experiment run."""
    if all_samples:
        return sorted(path for path in data_root.glob("*.txt") if path.is_file())
    if input_path is None:
        raise ValueError("input_path must be provided when all_samples is False")
    return [input_path]


def _print_result(result: dict[str, object]) -> None:
    """Print a stable per-document summary."""
    print(f"document_id: {result['document_id']}")
    print(f"units: {result['units']}")
    print(f"links: {result['links']}")
    print(f"nodes: {result['nodes']}")
    print(f"edges: {result['edges']}")
    print(f"relation_distribution: {json.dumps(result['relation_distribution'], sort_keys=True)}")
    print(f"unit_type_distribution: {json.dumps(result['unit_type_distribution'], sort_keys=True)}")
    print(f"graph_validation_passed: {result['graph_validation_passed']}")
    if result.get('heuristic_warning'):
        print(f"heuristic_warning: {result['heuristic_warning']}")
    if result.get('global_new_nodes_added') is not None:
        print(f"new_nodes_added: {result['global_new_nodes_added']}")
        print(f"reused_nodes: {result['global_reused_nodes']}")
        print(f"new_edges_added: {result['global_new_edges_added']}")
        print(f"total_nodes: {result['global_total_nodes']}")
        print(f"total_edges: {result['global_total_edges']}")
    if result.get('error'):
        print(f"error: {result['error']}")
    print(f"output_dir: {result['output_dir']}")


def _result_to_dict(result: PipelineRunResult) -> dict[str, object]:
    """Convert a run result to a JSON-serializable dictionary."""
    return {
        "document_id": result.document_id,
        "units": result.unit_count,
        "links": result.link_count,
        "nodes": result.node_count,
        "edges": result.edge_count,
        "relation_distribution": result.relation_distribution,
        "unit_type_distribution": result.unit_type_distribution,
        "graph_validation_passed": result.graph_validation_passed,
        "heuristic_warning": result.heuristic_warning,
        "global_new_nodes_added": result.global_new_nodes_added,
        "global_reused_nodes": result.global_reused_nodes,
        "global_new_edges_added": result.global_new_edges_added,
        "global_total_nodes": result.global_total_nodes,
        "global_total_edges": result.global_total_edges,
        "error": None,
        "output_dir": str(result.output_dir),
    }


def _failure_result(input_path: Path, output_dir: Path, error: str) -> dict[str, object]:
    """Create a summary entry for a failed document run."""
    return {
        "document_id": input_path.stem,
        "units": 0,
        "links": 0,
        "nodes": 0,
        "edges": 0,
        "relation_distribution": {},
        "unit_type_distribution": {},
        "graph_validation_passed": False,
        "heuristic_warning": None,
        "global_new_nodes_added": None,
        "global_reused_nodes": None,
        "global_new_edges_added": None,
        "global_total_nodes": None,
        "global_total_edges": None,
        "error": error,
        "output_dir": str(output_dir),
    }


if __name__ == "__main__":
    raise SystemExit(main())
