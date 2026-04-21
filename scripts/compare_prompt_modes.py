"""Compare full vs compact prompt modes on a controlled subset.

python3 scripts/compare_prompt_modes.py --backend qwen
"""

from __future__ import annotations

import argparse
import csv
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
from src.utils.output_paths import resolve_comparison_output_dir, resolve_run_namespace

from scripts.run_experiment import _validate_controlled_corpus


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for prompt-mode comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["gpt", "qwen"], default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--dataset", choices=["controlled"], default="controlled")
    parser.add_argument("--limit", type=int, default=4, help="Number of controlled-corpus documents to compare.")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat count for the same subset.")
    parser.add_argument("--merge-mode", choices=["canonical", "append_only"], default="canonical")
    parser.add_argument("--canonicalization-mode", choices=["full", "weak"], default="full")
    parser.add_argument("--output-root", type=Path, default=None)
    return parser


def main() -> int:
    """Run full and compact prompt modes on the same subset and compare outputs."""
    args = build_parser().parse_args()
    config = load_project_config(args.config)
    backend_name = args.backend or config.backend
    output_root = args.output_root or config.output_root
    input_paths, dataset_root, manifest_path = _resolve_controlled_subset(args.limit)

    backend = _build_backend(
        backend_name=backend_name,
        config=config,
    )
    runner = PipelineRunner(backend=backend, prompt_root=config.prompt_root)

    compare_root = ensure_directory(
        resolve_comparison_output_dir(
            output_root,
            backend=backend_name,
            comparison_name="prompt_mode_compare",
        )
    )
    report_rows: list[dict[str, object]] = []
    mode_aggregates: dict[str, dict[str, object]] = {}

    for prompt_mode in ("full", "compact"):
        results = _run_mode(
            runner=runner,
            input_paths=input_paths,
            output_root=output_root,
            backend_name=backend_name,
            merge_mode=args.merge_mode,
            canonicalization_mode=args.canonicalization_mode,
            prompt_mode=prompt_mode,
            repeat=args.repeat,
            config=config,
            dataset_root=dataset_root,
            manifest_path=manifest_path,
            config_path=args.config,
        )
        aggregate = _aggregate_mode_results(results)
        mode_aggregates[prompt_mode] = aggregate
        report_rows.append({"prompt_mode": prompt_mode, **aggregate})

    json_path = compare_root / "prompt_mode_comparison.json"
    csv_path = compare_root / "prompt_mode_comparison.csv"
    comparison_config = {
        "backend": backend_name,
        "dataset": args.dataset,
        "dataset_root": str(dataset_root),
        "manifest_path": str(manifest_path),
        "merge_mode": args.merge_mode,
        "canonicalization_mode": args.canonicalization_mode,
        "repeat": args.repeat,
        "limit": len(input_paths),
        "comparison_output_dir": str(compare_root),
    }
    write_json(
        json_path,
        {
            **comparison_config,
            "comparison": report_rows,
        },
    )
    write_json(compare_root / "config_snapshot.json", comparison_config)
    _write_csv(csv_path, report_rows)

    print(f"dataset_root: {dataset_root}")
    print(f"manifest_path: {manifest_path}")
    print(f"comparison_json: {json_path}")
    print(f"comparison_csv: {csv_path}")
    print(f"resolved_output_dir: {compare_root}")
    print("comparison_rows:")
    for row in report_rows:
        print(json.dumps(row, sort_keys=True))
    return 0


def _resolve_controlled_subset(limit: int) -> tuple[list[Path], Path, Path]:
    """Resolve a stable controlled-corpus subset from the shared manifest."""
    controlled_root = Path("data/raw/controlled_corpus")
    manifest_path = controlled_root / "manifest.json"
    input_paths = _validate_controlled_corpus(controlled_root, manifest_path)
    return input_paths[:limit], controlled_root, manifest_path


def _build_backend(*, backend_name: str, config: object) -> GPTBackend | QwenBackend:
    """Instantiate the selected backend using the project config."""
    if backend_name == "qwen":
        return QwenBackend(
            model_name=config.model_name,
            api_key_env=config.api_key_env,
            base_url=config.base_url,
            temperature=config.temperature,
            max_retries=config.max_retries,
            timeout_seconds=config.timeout_seconds,
        )
    return GPTBackend(model_name=config.model_name)


def _run_mode(
    *,
    runner: PipelineRunner,
    input_paths: list[Path],
    output_root: Path,
    backend_name: str,
    merge_mode: str,
    canonicalization_mode: str,
    prompt_mode: str,
    repeat: int,
    config: object,
    dataset_root: Path,
    manifest_path: Path,
    config_path: Path,
) -> list[PipelineRunResult]:
    """Run one prompt mode across the selected subset."""
    output_namespace = resolve_run_namespace(
        backend=backend_name,
        merge_mode=merge_mode,
        canonicalization_mode=canonicalization_mode,
        prompt_mode=prompt_mode,
    )
    results: list[PipelineRunResult] = []
    for repeat_index in range(1, repeat + 1):
        for input_path in input_paths:
            results.append(
                runner.run_path(
                    input_path=input_path,
                    output_root=output_root,
                    output_namespace=output_namespace,
                    merge_mode=merge_mode,
                    canonicalization_mode=canonicalization_mode,
                    prompt_mode=prompt_mode,
                    config_snapshot={
                        "backend": backend_name,
                        "dataset": "controlled",
                        "dataset_root": str(dataset_root),
                        "manifest_path": str(manifest_path),
                        "merge_mode": merge_mode,
                        "canonicalization_mode": canonicalization_mode,
                        "prompt_mode": prompt_mode,
                        "repeat": repeat,
                        "repeat_index": repeat_index,
                        "input": str(input_path),
                        "config_path": str(config_path),
                        "model_name": config.model_name,
                        "temperature": config.temperature,
                        "max_retries": config.max_retries,
                        "timeout_seconds": config.timeout_seconds,
                    },
                )
            )
    return results


def _aggregate_mode_results(results: list[PipelineRunResult]) -> dict[str, object]:
    """Aggregate the requested prompt-comparison metrics for one mode."""
    total_api_calls = sum(result.prompt_profile_summary.total_api_calls for result in results)
    total_prompt_tokens_est = sum(result.prompt_profile_summary.total_prompt_tokens_est for result in results)
    total_latency_sec = round(sum(result.prompt_profile_summary.total_latency_sec for result in results), 6)
    total_repair_calls = sum(result.prompt_profile_summary.total_repair_calls for result in results)
    total_units = sum(result.unit_count for result in results)
    total_links = sum(result.link_count for result in results)
    graph_validation_passed = all(result.graph_validation_passed for result in results)
    document_count = len(results)
    return {
        "document_count": document_count,
        "total_api_calls": total_api_calls,
        "total_prompt_tokens_est": total_prompt_tokens_est,
        "mean_prompt_tokens_est_per_call": (
            round(total_prompt_tokens_est / total_api_calls, 6) if total_api_calls else 0.0
        ),
        "total_latency_sec": total_latency_sec,
        "mean_latency_sec_per_call": round(total_latency_sec / total_api_calls, 6) if total_api_calls else 0.0,
        "total_repair_calls": total_repair_calls,
        "units_extracted": total_units,
        "links_inferred": total_links,
        "graph_validation_passed": graph_validation_passed,
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write the comparison rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "prompt_mode",
        "document_count",
        "total_api_calls",
        "total_prompt_tokens_est",
        "mean_prompt_tokens_est_per_call",
        "total_latency_sec",
        "mean_latency_sec_per_call",
        "total_repair_calls",
        "units_extracted",
        "links_inferred",
        "graph_validation_passed",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    raise SystemExit(main())
