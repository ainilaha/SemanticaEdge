"""CLI entrypoint for backend-specific experiment runs."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backends import build_backend
from src.canonicalization import CANONICALIZATION_MODES
from src.pipeline import PipelineRunResult, PipelineRunner
from src.utils import load_project_config
from src.utils.files import ensure_directory, write_json
from src.utils.output_paths import resolve_run_namespace, resolve_run_output_dir


@dataclass(slots=True)
class ResolvedDataset:
    """Resolved input selection with reproducibility metadata."""

    name: str
    input_paths: list[Path]
    dataset_root: Path | None
    manifest_path: Path | None


@dataclass(frozen=True, slots=True)
class ExperimentCondition:
    """One concrete merge/canonicalization condition for a batch run."""

    merge_mode: str
    canonicalization_mode: str | None

    @property
    def canonicalization_mode_or_default(self) -> str:
        """Return the effective canonicalization mode used for output routing."""
        return self.canonicalization_mode or "full"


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
    parser.add_argument("--canonicalization-mode", choices=sorted(CANONICALIZATION_MODES), default="full")
    parser.add_argument("--prompt-mode", choices=["full", "compact"], default="full")
    parser.add_argument("--all-conditions", action="store_true", help="Run canonical_full, canonical_weak, and append_only in one command.")
    parser.add_argument("--model-name", default=None, help="Override the configured backend model for this run.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--output-root", type=Path, default=None)
    return parser


def main() -> int:
    """Run one or more experiment documents through the configured backend pipeline."""
    args = build_parser().parse_args()
    config = load_project_config(args.config)
    backend_name = args.backend or config.backend
    output_root = args.output_root or config.output_root
    resolved_dataset = _resolve_dataset(args.input, config.data_root, args.all_samples, args.dataset)
    dataset_name = resolved_dataset.name

    if resolved_dataset.dataset_root is not None:
        print(f"dataset_root: {resolved_dataset.dataset_root}")
    if resolved_dataset.manifest_path is not None:
        print(f"manifest_path: {resolved_dataset.manifest_path}")

    if args.repeat < 1:
        raise SystemExit("--repeat must be at least 1.")
    conditions = _resolve_conditions(
        all_conditions=args.all_conditions,
        merge_mode=args.merge_mode,
        canonicalization_mode=args.canonicalization_mode,
    )
    exit_code = 0
    for condition in conditions:
        condition_name = _condition_name(condition, prompt_mode=args.prompt_mode)
        print(f"Running condition: {condition_name}")
        run_failed = _run_condition(
            backend_name=backend_name,
            config=config,
            output_root=output_root,
            resolved_dataset=resolved_dataset,
            dataset_name=dataset_name,
            repeat=args.repeat,
            prompt_mode=args.prompt_mode,
            model_name=args.model_name,
            config_path=args.config,
            all_samples=args.all_samples,
            dataset_arg=args.dataset,
            condition=condition,
        )
        exit_code = max(exit_code, 1 if run_failed else 0)
    return exit_code


def _run_condition(
    *,
    backend_name: str,
    config: object,
    output_root: Path,
    resolved_dataset: ResolvedDataset,
    dataset_name: str,
    repeat: int,
    prompt_mode: str,
    model_name: str | None,
    config_path: Path,
    all_samples: bool,
    dataset_arg: str | None,
    condition: ExperimentCondition,
) -> bool:
    """Execute one merge/canonicalization condition and persist its isolated outputs."""
    effective_canonicalization_mode = condition.canonicalization_mode_or_default
    reported_canonicalization_mode = condition.canonicalization_mode
    backend = build_backend(backend_name=backend_name, config=config, model_name=model_name)
    model_id = get_model_id(backend)
    output_namespace = resolve_run_namespace(
        model_id=model_id,
        merge_mode=condition.merge_mode,
        canonicalization_mode=effective_canonicalization_mode,
        prompt_mode=prompt_mode,
    )
    run_output_dir = resolve_run_output_dir(
        output_root,
        model_id=model_id,
        merge_mode=condition.merge_mode,
        canonicalization_mode=effective_canonicalization_mode,
        prompt_mode=prompt_mode,
    )
    _reset_run_output_dir(run_output_dir)
    runner = PipelineRunner(backend=backend, prompt_root=config.prompt_root)
    base_input_paths = resolved_dataset.input_paths

    results: list[dict[str, object]] = []
    had_failures = False
    total_reused_nodes = 0
    total_new_nodes = 0
    total_new_edges = 0
    total_canonical_reused_nodes = 0
    total_canonical_new_nodes = 0
    total_canonical_new_edges = 0
    total_new_provenance_records = 0
    total_api_calls = 0
    total_prompt_chars = 0
    total_prompt_tokens_est = 0
    total_response_chars = 0
    total_response_tokens_est = 0
    total_latency_sec = 0.0
    total_repair_calls = 0
    all_profile_records: list[dict[str, object]] = []

    for repeat_index in range(1, repeat + 1):
        for input_path in base_input_paths:
            try:
                result = runner.run_path(
                    input_path=input_path,
                    output_root=output_root,
                    output_namespace=output_namespace,
                    merge_mode=condition.merge_mode,
                    canonicalization_mode=effective_canonicalization_mode,
                    prompt_mode=prompt_mode,
                    config_snapshot={
                        "backend": backend_name,
                        "merge_mode": condition.merge_mode,
                        "canonicalization_mode": reported_canonicalization_mode,
                        "prompt_mode": prompt_mode,
                        "model_name": backend.model_name,
                        "temperature": config.temperature,
                        "max_retries": config.max_retries,
                        "timeout_seconds": config.timeout_seconds,
                        "dataset": dataset_name,
                        "dataset_root": (
                            None if resolved_dataset.dataset_root is None else str(resolved_dataset.dataset_root)
                        ),
                        "manifest_path": (
                            None if resolved_dataset.manifest_path is None else str(resolved_dataset.manifest_path)
                        ),
                        "repeat": repeat,
                        "repeat_index": repeat_index,
                        "output_root": str(output_root),
                        "output_namespace": str(output_namespace),
                        "run_output_dir": str(run_output_dir),
                        "data_root": str(config.data_root),
                        "input": str(input_path),
                        "config_path": str(config_path),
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
                total_api_calls += result.prompt_profile_summary.total_api_calls
                total_prompt_chars += result.prompt_profile_summary.total_prompt_chars
                total_prompt_tokens_est += result.prompt_profile_summary.total_prompt_tokens_est
                total_response_chars += result.prompt_profile_summary.total_response_chars
                total_response_tokens_est += result.prompt_profile_summary.total_response_tokens_est
                total_latency_sec += result.prompt_profile_summary.total_latency_sec
                total_repair_calls += result.prompt_profile_summary.total_repair_calls
                all_profile_records.extend(result.prompt_profile_records)
            except Exception as exc:
                had_failures = True
                failed_output_dir = run_output_dir / input_path.stem
                profile_summary, profile_records = _load_profile_artifacts(failed_output_dir)
                result_dict = _failure_result(
                    input_path,
                    failed_output_dir,
                    str(exc),
                    repeat_index,
                    condition.merge_mode,
                    reported_canonicalization_mode,
                    prompt_mode,
                    prompt_profile_summary=profile_summary,
                )
                total_api_calls += int(profile_summary["total_api_calls"])
                total_prompt_chars += int(profile_summary["total_prompt_chars"])
                total_prompt_tokens_est += int(profile_summary["total_prompt_tokens_est"])
                total_response_chars += int(profile_summary["total_response_chars"])
                total_response_tokens_est += int(profile_summary["total_response_tokens_est"])
                total_latency_sec += float(profile_summary["total_latency_sec"])
                total_repair_calls += int(profile_summary["total_repair_calls"])
                all_profile_records.extend(profile_records)
                _print_result(result_dict)
            results.append(result_dict)

    summary = {
        "backend": backend_name,
        "merge_mode": condition.merge_mode,
        "canonicalization_mode": reported_canonicalization_mode,
        "prompt_mode": prompt_mode,
        "dataset": dataset_name,
        "dataset_root": None if resolved_dataset.dataset_root is None else str(resolved_dataset.dataset_root),
        "manifest_path": None if resolved_dataset.manifest_path is None else str(resolved_dataset.manifest_path),
        "model_name": backend.model_name,
        "document_count": len(results),
        "repeat": repeat,
        "repeat_command": _repeat_command(
            backend_name,
            repeat,
            condition.merge_mode,
            reported_canonicalization_mode,
            prompt_mode,
            dataset_arg,
        ),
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
        "prompt_profile_summary": {
            "token_estimation_method": "approx_chars_div_4",
            "total_api_calls": total_api_calls,
            "total_prompt_chars": total_prompt_chars,
            "total_prompt_tokens_est": total_prompt_tokens_est,
            "total_response_chars": total_response_chars,
            "total_response_tokens_est": total_response_tokens_est,
            "total_latency_sec": round(total_latency_sec, 6),
            "mean_latency_sec_per_call": round(total_latency_sec / total_api_calls, 6) if total_api_calls else 0.0,
            "mean_prompt_tokens_est_per_call": (
                round(total_prompt_tokens_est / total_api_calls, 6) if total_api_calls else 0.0
            ),
            "mean_response_tokens_est_per_call": (
                round(total_response_tokens_est / total_api_calls, 6) if total_api_calls else 0.0
            ),
            "total_repair_calls": total_repair_calls,
        },
        "documents": results,
    }
    run_config_snapshot = {
        "backend": backend_name,
        "dataset": dataset_name,
        "dataset_root": None if resolved_dataset.dataset_root is None else str(resolved_dataset.dataset_root),
        "manifest_path": None if resolved_dataset.manifest_path is None else str(resolved_dataset.manifest_path),
        "merge_mode": condition.merge_mode,
        "canonicalization_mode": reported_canonicalization_mode,
        "prompt_mode": prompt_mode,
        "model_name": backend.model_name,
        "temperature": config.temperature,
        "max_retries": config.max_retries,
        "timeout_seconds": config.timeout_seconds,
        "repeat": repeat,
        "output_root": str(output_root),
        "run_output_dir": str(run_output_dir),
        "config_path": str(config_path),
    }
    run_dir = ensure_directory(run_output_dir)
    write_json(run_dir / "config_snapshot.json", run_config_snapshot)
    summary_path = run_dir / "summary.json"
    write_json(summary_path, summary)
    print(f"batch_total_reused_nodes: {total_reused_nodes}")
    print(f"batch_total_new_nodes: {total_new_nodes}")
    print(f"batch_total_new_edges: {total_new_edges}")
    if condition.merge_mode == "canonical":
        print(f"batch_total_canonical_reused_nodes: {total_canonical_reused_nodes}")
        print(f"batch_total_canonical_new_nodes: {total_canonical_new_nodes}")
        print(f"batch_total_canonical_new_edges: {total_canonical_new_edges}")
    print(f"batch_total_new_provenance_records: {total_new_provenance_records}")
    if all_samples or dataset_arg is not None:
        print(
            f"repeat_command: {_repeat_command(backend_name, repeat, condition.merge_mode, reported_canonicalization_mode, prompt_mode, dataset_arg)}"
        )
    print(f"summary_json: {summary_path}")
    print(f"resolved_output_dir: {run_output_dir}")
    _print_profile_summary(
        total_api_calls=total_api_calls,
        total_prompt_chars=total_prompt_chars,
        total_prompt_tokens_est=total_prompt_tokens_est,
        total_response_chars=total_response_chars,
        total_response_tokens_est=total_response_tokens_est,
        total_latency_sec=total_latency_sec,
        total_repair_calls=total_repair_calls,
    )
    _print_top_profile_records(all_profile_records)
    return had_failures


def get_model_id(backend: object) -> str:
    """Return the canonical model identifier used for output namespaces."""
    return str(getattr(backend, "model_name"))


def _reset_run_output_dir(run_output_dir: Path) -> None:
    """Remove stale run artifacts so each experiment condition starts from an empty graph."""
    if run_output_dir.exists():
        print(f"reset_output_dir: {run_output_dir}")
        shutil.rmtree(run_output_dir)
    ensure_directory(run_output_dir)


def _resolve_conditions(
    *,
    all_conditions: bool,
    merge_mode: str,
    canonicalization_mode: str,
) -> list[ExperimentCondition]:
    """Return the condition list for one CLI invocation."""
    if all_conditions:
        return [
            ExperimentCondition(merge_mode="canonical", canonicalization_mode="full"),
            ExperimentCondition(merge_mode="canonical", canonicalization_mode="weak"),
            ExperimentCondition(merge_mode="append_only", canonicalization_mode=None),
        ]
    return [ExperimentCondition(merge_mode=merge_mode, canonicalization_mode=canonicalization_mode)]


def _condition_name(condition: ExperimentCondition, *, prompt_mode: str) -> str:
    """Return the stable display/output name for one condition."""
    return str(
        resolve_run_namespace(
            model_id="model",
            merge_mode=condition.merge_mode,
            canonicalization_mode=condition.canonicalization_mode_or_default,
            prompt_mode=prompt_mode,
        ).name
    )


def _resolve_dataset(
    input_path: Path | None,
    data_root: Path,
    all_samples: bool,
    dataset: str | None,
) -> ResolvedDataset:
    """Resolve one or many input paths plus dataset metadata for the experiment run."""
    if dataset == "controlled":
        controlled_root = Path("data/raw/controlled_corpus")
        manifest_path = controlled_root / "manifest.json"
        input_paths = _validate_controlled_corpus(controlled_root, manifest_path)
        return ResolvedDataset(
            name="controlled",
            input_paths=input_paths,
            dataset_root=controlled_root,
            manifest_path=manifest_path,
        )
    if all_samples:
        return ResolvedDataset(
            name="samples",
            input_paths=sorted(path for path in data_root.glob("*.txt") if path.is_file()),
            dataset_root=data_root,
            manifest_path=None,
        )
    if input_path is None:
        raise SystemExit("Provide --input, use --all-samples, or set --dataset controlled.")
    return ResolvedDataset(
        name="single_input",
        input_paths=[input_path],
        dataset_root=input_path.parent,
        manifest_path=None,
    )


def _validate_controlled_corpus(controlled_root: Path, manifest_path: Path) -> list[Path]:
    """Validate the shared controlled corpus manifest and return stable ordered inputs."""
    if not manifest_path.exists():
        raise SystemExit(f"Controlled dataset manifest is missing: {manifest_path}")

    try:
        manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Controlled dataset manifest is invalid JSON: {manifest_path}") from exc

    if not isinstance(manifest_payload, list):
        raise SystemExit(f"Controlled dataset manifest must be a JSON list: {manifest_path}")

    input_paths: list[Path] = []
    for index, entry in enumerate(manifest_payload, start=1):
        if not isinstance(entry, dict):
            raise SystemExit(f"Controlled dataset manifest entry {index} is not an object: {manifest_path}")
        filename = entry.get("filename")
        if not isinstance(filename, str) or not filename.strip():
            raise SystemExit(f"Controlled dataset manifest entry {index} is missing a valid filename: {manifest_path}")
        path = controlled_root / filename
        if not path.exists():
            raise SystemExit(f"Controlled dataset file listed in manifest does not exist: {path}")
        if not path.is_file():
            raise SystemExit(f"Controlled dataset manifest entry is not a file: {path}")
        input_paths.append(path)

    if not input_paths:
        raise SystemExit(f"Controlled dataset manifest contains no files: {manifest_path}")
    return input_paths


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
    print(f"canonicalization_mode: {result['canonicalization_mode']}")
    print(f"prompt_mode: {result['prompt_mode']}")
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
    profile_summary = result.get("prompt_profile_summary")
    if isinstance(profile_summary, dict):
        print(f"total_api_calls: {profile_summary['total_api_calls']}")
        print(f"total_latency_sec: {profile_summary['total_latency_sec']}")
        print(f"total_prompt_tokens_est: {profile_summary['total_prompt_tokens_est']}")
        print(f"total_response_tokens_est: {profile_summary['total_response_tokens_est']}")
        print(f"total_repair_calls: {profile_summary['total_repair_calls']}")
        print(f"prompt_profile_csv: {result['prompt_profile_path']}")
    print(f"output_dir: {result['output_dir']}")


def _repeat_command(
    backend_name: str,
    repeat_count: int,
    merge_mode: str,
    canonicalization_mode: str | None,
    prompt_mode: str,
    dataset: str | None,
) -> str:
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
    if merge_mode == "canonical" and canonicalization_mode != "full":
        parts.append(f"--canonicalization-mode {canonicalization_mode}")
    if prompt_mode != "full":
        parts.append(f"--prompt-mode {prompt_mode}")
    return " ".join(parts)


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
        "canonicalization_mode": result.canonicalization_mode,
        "prompt_mode": result.prompt_mode,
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
        "prompt_profile_path": str(result.prompt_profile_path),
        "prompt_profile_summary_path": str(result.prompt_profile_summary_path),
        "prompt_profile_summary": result.prompt_profile_summary.to_dict(),
        "error": None,
        "output_dir": str(result.output_dir),
    }


def _failure_result(
    input_path: Path,
    output_dir: Path,
    error: str,
    repeat_index: int,
    merge_mode: str,
    canonicalization_mode: str,
    prompt_mode: str,
    prompt_profile_summary: dict[str, object] | None = None,
) -> dict[str, object]:
    """Create a summary entry for a failed document run."""
    profile_summary = prompt_profile_summary or {
        "total_api_calls": 0,
        "total_prompt_chars": 0,
        "total_prompt_tokens_est": 0,
        "total_response_chars": 0,
        "total_response_tokens_est": 0,
        "total_latency_sec": 0.0,
        "mean_latency_sec_per_call": 0.0,
        "mean_prompt_tokens_est_per_call": 0.0,
        "mean_response_tokens_est_per_call": 0.0,
        "total_repair_calls": 0,
    }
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
        "canonicalization_mode": canonicalization_mode,
        "prompt_mode": prompt_mode,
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
        "prompt_profile_path": str(output_dir / "prompt_profile.csv"),
        "prompt_profile_summary_path": str(output_dir / "prompt_profile_summary.json"),
        "prompt_profile_summary": profile_summary,
        "error": error,
        "output_dir": str(output_dir),
    }


def _load_profile_artifacts(output_dir: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Load profiling artifacts produced before a failed document run exited."""
    summary_path = output_dir / "prompt_profile_summary.json"
    csv_path = output_dir / "prompt_profile.csv"
    profile_summary = {
        "total_api_calls": 0,
        "total_prompt_chars": 0,
        "total_prompt_tokens_est": 0,
        "total_response_chars": 0,
        "total_response_tokens_est": 0,
        "total_latency_sec": 0.0,
        "mean_latency_sec_per_call": 0.0,
        "mean_prompt_tokens_est_per_call": 0.0,
        "mean_response_tokens_est_per_call": 0.0,
        "total_repair_calls": 0,
    }
    if summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        loaded_summary = payload.get("aggregate")
        if isinstance(loaded_summary, dict):
            profile_summary = loaded_summary

    records: list[dict[str, object]] = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            records = [dict(row) for row in reader]
        for record in records:
            record["prompt_chars"] = int(record["prompt_chars"])
            record["prompt_tokens_est"] = int(record["prompt_tokens_est"])
            record["response_chars"] = int(record["response_chars"])
            record["response_tokens_est"] = int(record["response_tokens_est"])
            record["latency_sec"] = float(record["latency_sec"])
            record["repair_count"] = int(record["repair_count"])
            record["success"] = str(record["success"]).lower() == "true"
    return profile_summary, records


def _print_profile_summary(
    *,
    total_api_calls: int,
    total_prompt_chars: int,
    total_prompt_tokens_est: int,
    total_response_chars: int,
    total_response_tokens_est: int,
    total_latency_sec: float,
    total_repair_calls: int,
) -> None:
    """Print aggregate backend profiling metrics for the batch."""
    print(f"profile_total_api_calls: {total_api_calls}")
    print(f"profile_total_prompt_chars: {total_prompt_chars}")
    print(f"profile_total_prompt_tokens_est: {total_prompt_tokens_est}")
    print(f"profile_total_response_chars: {total_response_chars}")
    print(f"profile_total_response_tokens_est: {total_response_tokens_est}")
    print(f"profile_total_latency_sec: {round(total_latency_sec, 6)}")
    print(
        "profile_mean_latency_sec_per_call: "
        f"{round(total_latency_sec / total_api_calls, 6) if total_api_calls else 0.0}"
    )
    print(
        "profile_mean_prompt_tokens_est_per_call: "
        f"{round(total_prompt_tokens_est / total_api_calls, 6) if total_api_calls else 0.0}"
    )
    print(
        "profile_mean_response_tokens_est_per_call: "
        f"{round(total_response_tokens_est / total_api_calls, 6) if total_api_calls else 0.0}"
    )
    print(f"profile_total_repair_calls: {total_repair_calls}")


def _print_top_profile_records(records: list[dict[str, object]]) -> None:
    """Print the slowest and largest profiled calls for quick inspection."""
    if not records:
        print("slowest_calls: []")
        print("largest_prompts: []")
        return

    slowest = sorted(records, key=lambda record: float(record["latency_sec"]), reverse=True)[:5]
    largest = sorted(records, key=lambda record: int(record["prompt_tokens_est"]), reverse=True)[:5]
    print("slowest_calls:")
    for record in slowest:
        print(
            json.dumps(
                {
                    "document_id": record["document_id"],
                    "stage": record["stage"],
                    "latency_sec": record["latency_sec"],
                    "prompt_tokens_est": record["prompt_tokens_est"],
                    "success": record["success"],
                },
                sort_keys=True,
            )
        )
    print("largest_prompts:")
    for record in largest:
        print(
            json.dumps(
                {
                    "document_id": record["document_id"],
                    "stage": record["stage"],
                    "prompt_tokens_est": record["prompt_tokens_est"],
                    "prompt_chars": record["prompt_chars"],
                    "success": record["success"],
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    raise SystemExit(main())
