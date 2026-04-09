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
    parser.add_argument(
        "--dataset",
        choices=["controlled"],
        default=None,
        help="Select a predefined dataset root. `controlled` uses data/raw/controlled_corpus/.",
    )
    parser.add_argument("--repeat", type=int, default=1, help="Repeat the same input set multiple times.")
    parser.add_argument("--merge-mode", choices=["canonical", "append_only"], default="canonical")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--output-root", type=Path, default=None)
    return parser


def main() -> int:
    """Run one or more experiment documents through the configured backend pipeline."""
    args = build_parser().parse_args()
    config = load_project_config(args.config)
    backend_name = args.backend or config.backend
    output_root = args.output_root or config.output_root
    output_namespace = _output_namespace(backend_name, args.merge_mode)
    dataset_name = args.dataset or ("samples" if args.all_samples else "single_input")

    if args.repeat < 1:
        raise SystemExit("--repeat must be at least 1.")
    if args.dataset is None and not args.all_samples and args.input is None:
        raise SystemExit("Provide --input, use --all-samples, or set --dataset controlled.")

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
    base_input_paths = _resolve_input_paths(args.input, config.data_root, args.all_samples, args.dataset)

    results: list[dict[str, object]] = []
    had_failures = False
    total_reused_nodes = 0
    total_new_nodes = 0
    total_new_edges = 0
    total_canonical_reused_nodes = 0
    total_canonical_new_nodes = 0
    total_canonical_new_edges = 0
    total_new_provenance_records = 0

    for repeat_index in range(1, args.repeat + 1):
        for input_path in base_input_paths:
            try:
                result = runner.run_path(
                    input_path=input_path,
                    output_root=output_root,
                    output_namespace=output_namespace,
                    merge_mode=args.merge_mode,
                    config_snapshot={
                        "backend": backend_name,
                        "merge_mode": args.merge_mode,
                        "model_name": config.model_name,
                        "temperature": config.temperature,
                        "max_retries": config.max_retries,
                        "timeout_seconds": config.timeout_seconds,
                        "dataset": dataset_name,
                        "repeat": args.repeat,
                        "repeat_index": repeat_index,
                        "output_root": str(output_root),
                        "output_namespace": output_namespace,
                        "data_root": str(config.data_root),
                        "input": str(input_path),
                        "config_path": str(args.config),
                    },
                )
                result_dict = _result_to_dict(result, repeat_index)
                _print_result(result_dict)
                total_reused_nodes += result.global_reused_nodes or 0
                total_new_nodes += result.global_new_nodes_added or 0
                total_new_edges += result.global_new_edges_added or 0
                total_canonical_reused_nodes += result.canonical_reused_nodes or 0
                total_canonical_new_nodes += result.canonical_new_nodes_added or 0
                total_canonical_new_edges += result.canonical_new_edges_added or 0
                total_new_provenance_records += result.provenance_new_records or 0
            except Exception as exc:
                had_failures = True
                result_dict = _failure_result(
                    input_path,
                    output_root / output_namespace / input_path.stem,
                    str(exc),
                    repeat_index,
                    args.merge_mode,
                )
                _print_result(result_dict)
            results.append(result_dict)

    summary = {
        "backend": backend_name,
        "merge_mode": args.merge_mode,
        "dataset": dataset_name,
        "model_name": config.model_name,
        "document_count": len(results),
        "repeat": args.repeat,
        "repeat_command": _repeat_command(backend_name, args.repeat, args.merge_mode, args.dataset),
        "timeout_seconds": config.timeout_seconds,
        "batch_totals": {
            "total_reused_nodes": total_reused_nodes,
            "total_new_nodes": total_new_nodes,
            "total_new_edges": total_new_edges,
            "total_canonical_reused_nodes": total_canonical_reused_nodes,
            "total_canonical_new_nodes": total_canonical_new_nodes,
            "total_canonical_new_edges": total_canonical_new_edges,
            "total_new_provenance_records": total_new_provenance_records,
        },
        "documents": results,
    }
    summary_path = ensure_directory(output_root / output_namespace) / "summary.json"
    write_json(summary_path, summary)
    if backend_name == "qwen":
        print(f"batch_total_reused_nodes: {total_reused_nodes}")
        print(f"batch_total_new_nodes: {total_new_nodes}")
        print(f"batch_total_new_edges: {total_new_edges}")
        if args.merge_mode == "canonical":
            print(f"batch_total_canonical_reused_nodes: {total_canonical_reused_nodes}")
            print(f"batch_total_canonical_new_nodes: {total_canonical_new_nodes}")
            print(f"batch_total_canonical_new_edges: {total_canonical_new_edges}")
        print(f"batch_total_new_provenance_records: {total_new_provenance_records}")
        if args.all_samples or args.dataset is not None:
            print(f"repeat_command: {_repeat_command(backend_name, args.repeat, args.merge_mode, args.dataset)}")
    print(f"summary_json: {summary_path}")
    return 1 if had_failures else 0


def _resolve_input_paths(
    input_path: Path | None,
    data_root: Path,
    all_samples: bool,
    dataset: str | None,
) -> list[Path]:
    """Resolve one or many input paths for the experiment run."""
    if dataset == "controlled":
        controlled_root = Path("data/raw/controlled_corpus")
        return sorted(path for path in controlled_root.rglob("*.txt") if path.is_file())
    if all_samples:
        return sorted(path for path in data_root.glob("*.txt") if path.is_file())
    if input_path is None:
        raise ValueError("input_path must be provided when all_samples is False")
    return [input_path]


def _print_result(result: dict[str, object]) -> None:
    """Print a stable per-document summary."""
    print(f"document_id: {result['document_id']}")
    print(f"repeat_index: {result['repeat_index']}")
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
        if result["merge_mode"] == "canonical":
            print(f"new_canonical_nodes: {result['canonical_new_nodes_added']}")
            print(f"reused_canonical_nodes: {result['canonical_reused_nodes']}")
            print(f"new_canonical_edges: {result['canonical_new_edges_added']}")
        else:
            print(f"append_only_new_nodes_added: {result['append_only_new_nodes_added']}")
            print(f"append_only_reused_nodes: {result['append_only_reused_nodes']}")
            print(f"append_only_new_edges_added: {result['append_only_new_edges_added']}")
        print(f"new_provenance_records: {result['provenance_new_records']}")
        if result["merge_mode"] == "canonical":
            print(f"canonical_total_nodes: {result['canonical_total_nodes']}")
            print(f"canonical_total_edges: {result['canonical_total_edges']}")
        else:
            print(f"append_only_total_nodes: {result['append_only_total_nodes']}")
            print(f"append_only_total_edges: {result['append_only_total_edges']}")
    if result.get('error'):
        print(f"error: {result['error']}")
    print(f"output_dir: {result['output_dir']}")


def _repeat_command(backend_name: str, repeat_count: int, merge_mode: str, dataset: str | None) -> str:
    """Build a stable CLI example for repeated sample-set runs."""
    parts = [
        "python scripts/run_experiment.py",
        f"--backend {backend_name}",
    ]
    if dataset is not None:
        parts.append(f"--dataset {dataset}")
    else:
        parts.append("--all-samples")
    parts.append(f"--repeat {repeat_count}")
    if merge_mode != "canonical":
        parts.append(f"--merge-mode {merge_mode}")
    return " ".join(parts)


def _output_namespace(backend_name: str, merge_mode: str) -> str:
    """Choose the storage namespace for one backend and merge mode."""
    return backend_name if merge_mode == "canonical" else f"{backend_name}_{merge_mode}"


def _result_to_dict(result: PipelineRunResult, repeat_index: int) -> dict[str, object]:
    """Convert a run result to a JSON-serializable dictionary."""
    return {
        "document_id": result.document_id,
        "repeat_index": repeat_index,
        "units": result.unit_count,
        "links": result.link_count,
        "nodes": result.node_count,
        "edges": result.edge_count,
        "relation_distribution": result.relation_distribution,
        "unit_type_distribution": result.unit_type_distribution,
        "graph_validation_passed": result.graph_validation_passed,
        "heuristic_warning": result.heuristic_warning,
        "merge_mode": result.merge_mode,
        "global_new_nodes_added": result.global_new_nodes_added,
        "global_reused_nodes": result.global_reused_nodes,
        "global_new_edges_added": result.global_new_edges_added,
        "global_total_nodes": result.global_total_nodes,
        "global_total_edges": result.global_total_edges,
        "canonical_new_nodes_added": result.canonical_new_nodes_added,
        "canonical_reused_nodes": result.canonical_reused_nodes,
        "canonical_new_edges_added": result.canonical_new_edges_added,
        "provenance_new_records": result.provenance_new_records,
        "canonical_total_nodes": result.canonical_total_nodes,
        "canonical_total_edges": result.canonical_total_edges,
        "append_only_new_nodes_added": result.append_only_new_nodes_added,
        "append_only_reused_nodes": result.append_only_reused_nodes,
        "append_only_new_edges_added": result.append_only_new_edges_added,
        "append_only_total_nodes": result.append_only_total_nodes,
        "append_only_total_edges": result.append_only_total_edges,
        "error": None,
        "output_dir": str(result.output_dir),
    }


def _failure_result(
    input_path: Path,
    output_dir: Path,
    error: str,
    repeat_index: int,
    merge_mode: str,
) -> dict[str, object]:
    """Create a summary entry for a failed document run."""
    return {
        "document_id": input_path.stem,
        "repeat_index": repeat_index,
        "units": 0,
        "links": 0,
        "nodes": 0,
        "edges": 0,
        "relation_distribution": {},
        "unit_type_distribution": {},
        "graph_validation_passed": False,
        "heuristic_warning": None,
        "merge_mode": merge_mode,
        "global_new_nodes_added": None,
        "global_reused_nodes": None,
        "global_new_edges_added": None,
        "global_total_nodes": None,
        "global_total_edges": None,
        "canonical_new_nodes_added": None,
        "canonical_reused_nodes": None,
        "canonical_new_edges_added": None,
        "provenance_new_records": None,
        "canonical_total_nodes": None,
        "canonical_total_edges": None,
        "append_only_new_nodes_added": None,
        "append_only_reused_nodes": None,
        "append_only_new_edges_added": None,
        "append_only_total_nodes": None,
        "append_only_total_edges": None,
        "error": error,
        "output_dir": str(output_dir),
    }


if __name__ == "__main__":
    raise SystemExit(main())
