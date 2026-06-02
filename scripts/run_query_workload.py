"""Run a query-time workload for RAG and semantic-substrate QA variants.

Example:
python3 scripts/run_query_workload.py \
  --backend gpt \
  --substrate-dir outputs/gpt-5.2/canonical_full \
  --workload data/raw/controlled_corpus/query_workload.json \
  --repeat-queries 25
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backends import build_backend
from src.backends.base import BackendResult, LLMBackend
from src.backends.profiling import BackendCallProfiler, estimate_token_count
from src.utils import load_project_config
from src.utils.files import ensure_directory, write_json
from src.utils.prompts import load_prompt

GROUP_ALIASES = {
    "core": "core",
    "paraphrase": "paraphrase",
    "updates": "updates",
    "boundary": "boundary",
    "group_a_core": "core",
    "group_b_paraphrase": "paraphrase",
    "group_c_updates": "updates",
    "group_d_boundary": "boundary",
}
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "by",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "of",
    "or",
    "should",
    "the",
    "to",
    "what",
    "when",
    "where",
    "why",
}
TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")
METHOD_ORDER = ["rag", "append_only", "canonical_weak", "canonical_full"]
SUBSTRATE_METHODS = ["append_only", "canonical_weak", "canonical_full"]
DEFAULT_SUBSTRATE_DIRS = {
    "append_only": Path("outputs/gpt-5.2/append_only"),
    "canonical_weak": Path("outputs/gpt-5.2/canonical_weak"),
    "canonical_full": Path("outputs/gpt-5.2/canonical_full"),
}
METHOD_CONTEXT_TYPES = {
    "rag": "raw_documents",
    "append_only": "append_only_substrate",
    "canonical_weak": "weak_canonical_substrate",
    "canonical_full": "full_canonical_substrate",
}
RESULT_FIELDNAMES = [
    "query_index",
    "query_id",
    "query_instance_id",
    "base_query_id",
    "repeat_index",
    "group",
    "method",
    "query",
    "retrieved_items",
    "retrieved_items_count",
    "input_tokens_est",
    "output_tokens_est",
    "query_tokens_est",
    "latency_sec",
    "api_calls",
    "estimated_from_reused_call",
    "answer",
    "quality_score",
    "required_terms_coverage",
    "missing_terms",
]


@dataclass(frozen=True, slots=True)
class BaseQuerySpec:
    """One validated base query workload entry."""

    query_id: str
    query: str
    group: str
    required_terms: list[str]
    required_unit_ids: list[str]


@dataclass(frozen=True, slots=True)
class QueryInstance:
    """One concrete query instance after repeat/shuffle expansion."""

    query_instance_id: str
    base_query_id: str
    repeat_index: int
    query: str
    group: str
    required_terms: list[str]
    required_unit_ids: list[str]

    @property
    def query_id(self) -> str:
        """Return the stable instance identifier used by legacy consumers."""
        return self.query_instance_id


@dataclass(frozen=True, slots=True)
class CorpusDocument:
    """One raw corpus document used by the stateless RAG baseline."""

    document_id: str
    group: str
    path: Path
    text: str


@dataclass(frozen=True, slots=True)
class SubstrateNode:
    """One canonical substrate node."""

    node_id: str
    label: str
    canonical_text: str
    description: str
    unit_type: str


@dataclass(frozen=True, slots=True)
class SubstrateEdge:
    """One canonical substrate edge."""

    source: str
    target: str
    relation_type: str


@dataclass(frozen=True, slots=True)
class SubstrateStore:
    """Loaded canonical substrate context for query-time retrieval."""

    path: Path
    nodes: dict[str, SubstrateNode]
    edges: list[SubstrateEdge]


@dataclass(frozen=True, slots=True)
class RetrievedContext:
    """Prompt-ready retrieved context plus stable item identifiers."""

    items: list[dict[str, str]]
    item_ids: list[str]


@dataclass(frozen=True, slots=True)
class BuildCost:
    """Construction cost loaded from the substrate build run."""

    input_tokens: int
    output_tokens: int
    latency_sec: float
    api_calls: int
    source: str

    @property
    def total_tokens(self) -> int:
        """Return input plus output token estimates."""
        return self.input_tokens + self.output_tokens


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the query workload experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["qwen", "gpt"], default=None)
    parser.add_argument("--model-name", default=None, help="Override the query backend model.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--corpus-root", type=Path, default=Path("data/raw/controlled_corpus"))
    parser.add_argument("--workload", type=Path, default=Path("data/raw/controlled_corpus/query_workload.json"))
    parser.add_argument(
        "--substrate-dir",
        type=Path,
        default=DEFAULT_SUBSTRATE_DIRS["canonical_full"],
        help="Legacy alias for the full canonical substrate directory.",
    )
    parser.add_argument(
        "--append-substrate-dir",
        type=Path,
        default=DEFAULT_SUBSTRATE_DIRS["append_only"],
        help="Append-only substrate output directory.",
    )
    parser.add_argument(
        "--weak-substrate-dir",
        type=Path,
        default=DEFAULT_SUBSTRATE_DIRS["canonical_weak"],
        help="Weak canonical substrate output directory.",
    )
    parser.add_argument(
        "--full-substrate-dir",
        type=Path,
        default=None,
        help="Full canonical substrate output directory; defaults to --substrate-dir.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/query_workload"))
    parser.add_argument("--prompt", type=Path, default=Path("src/prompts/answer_query.md"))
    parser.add_argument("--top-k", type=int, default=8, help="Raw documents retrieved for the RAG baseline.")
    parser.add_argument("--top-m", type=int, default=4, help="Canonical nodes and adjacent edges retrieved for substrate QA.")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_ORDER,
        default=list(METHOD_ORDER),
        help="Methods to run. Defaults to all four query-time comparison methods.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional workload truncation for smoke tests.")
    parser.add_argument("--repeat-queries", type=int, default=1, help="Cycle through the base workload this many times.")
    parser.add_argument(
        "--shuffle-queries",
        action="store_true",
        help="Deterministically shuffle expanded query instances.",
    )
    parser.add_argument(
        "--query-max-retries",
        type=int,
        default=None,
        help="Retries per query backend call; defaults to the configured max_retries.",
    )
    parser.add_argument(
        "--query-retry-base-sleep-sec",
        type=float,
        default=2.0,
        help="Base sleep seconds for exponential retry backoff.",
    )
    parser.add_argument(
        "--reuse-repeat-calls",
        choices=["false", "true"],
        default="true",
        help=(
            "When true, call the backend once per base query and method, then reuse that "
            "answer for repeated instances while still counting per-instance token cost."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Use deterministic extractive answers without API calls.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing query workload outputs.")
    return parser


def main() -> int:
    """Run both query methods over the same workload and persist metrics."""
    args = build_parser().parse_args()
    if args.top_k < 1:
        raise SystemExit("--top-k must be at least 1.")
    if args.top_m < 1:
        raise SystemExit("--top-m must be at least 1.")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1 when provided.")
    if args.repeat_queries < 1:
        raise SystemExit("--repeat-queries must be at least 1.")
    if args.query_max_retries is not None and args.query_max_retries < 0:
        raise SystemExit("--query-max-retries must be non-negative.")
    if args.query_retry_base_sleep_sec < 0:
        raise SystemExit("--query-retry-base-sleep-sec must be non-negative.")
    reuse_repeat_calls = _parse_bool(args.reuse_repeat_calls)
    selected_methods = _normalize_methods(args.methods)
    if "rag" not in selected_methods:
        raise SystemExit("--methods must include rag so reductions can be computed against the baseline.")
    substrate_dirs = _substrate_dirs_from_args(args)

    config = load_project_config(args.config)
    query_max_retries = config.max_retries if args.query_max_retries is None else args.query_max_retries
    build_costs, construction_summaries = _load_selected_build_costs(substrate_dirs, selected_methods)
    construction_method = _construction_reference_method(selected_methods)
    build_cost = build_costs.get(construction_method, BuildCost(0, 0, 0.0, 0, "none"))
    construction_summary = construction_summaries.get(construction_method, {})
    construction_backend = _optional_str(construction_summary.get("backend"))
    backend_name = args.backend or construction_backend or config.backend
    if args.model_name is not None:
        model_name = args.model_name
    elif args.backend is None or args.backend == construction_backend:
        model_name = _optional_str(construction_summary.get("model_name"))
    else:
        model_name = None
    backend = build_backend(backend_name=backend_name, config=config, model_name=model_name)
    prompt_template = load_prompt(args.prompt)
    base_queries = _load_workload(args.workload, limit=args.limit)
    queries = _expand_query_workload(
        base_queries,
        repeat_count=args.repeat_queries,
        shuffle_queries=args.shuffle_queries,
    )
    corpus = _load_controlled_corpus(args.corpus_root)
    substrates = {
        method: _load_substrate(substrate_dirs[method])
        for method in selected_methods
        if method in SUBSTRATE_METHODS
    }

    output_dir = ensure_directory(args.output_dir)
    results_csv_path = output_dir / "query_results.csv"
    summary_path = output_dir / "query_summary.json"
    efficiency_csv_path = output_dir / "query_efficiency_summary.csv"
    efficiency_tex_path = output_dir / "query_efficiency_summary.tex"
    calls_dir = output_dir / "calls"
    _guard_output_paths(
        [results_csv_path, summary_path, efficiency_csv_path, efficiency_tex_path, calls_dir],
        overwrite=args.overwrite,
    )
    if args.overwrite and calls_dir.exists():
        shutil.rmtree(calls_dir)

    records: list[dict[str, object]] = []
    repeated_call_cache: dict[tuple[str, str], dict[str, object]] = {}
    for query_index, query in enumerate(queries, start=1):
        for method in selected_methods:
            if method == "rag":
                context = _retrieve_raw_context(query, corpus, top_k=args.top_k)
            else:
                context = _retrieve_substrate_context(query, substrates[method], top_m=args.top_m)
            records.append(
                _answer_or_reuse_query(
                    cache=repeated_call_cache,
                    reuse_repeat_calls=reuse_repeat_calls,
                    backend=backend,
                    prompt_template=prompt_template,
                    query=query,
                    query_index=query_index,
                    method=method,
                    context_type=METHOD_CONTEXT_TYPES[method],
                    context=context,
                    output_dir=output_dir,
                    dry_run=args.dry_run,
                    query_max_retries=query_max_retries,
                    retry_base_sleep_sec=args.query_retry_base_sleep_sec,
                )
            )

    executed_query_api_calls = sum(int(record["api_calls"]) for record in records)
    reused_query_records = sum(1 for record in records if bool(record.get("estimated_from_reused_call")))

    _validate_method_alignment(records, queries, selected_methods)
    _validate_distinct_input_token_counts(records, selected_methods)
    amortization_method = _amortization_method(selected_methods)
    cumulative_series, break_even_query_index = _compute_cumulative_series(
        records,
        queries,
        build_cost,
        substrate_method=amortization_method,
    )
    quality_by_method = _quality_by_method(records, selected_methods)
    quality_by_group_method = _quality_by_group_method(records, selected_methods)
    method_summary = _method_efficiency_summary(records, selected_methods)
    method_summary_by_method = {str(row["method"]): row for row in method_summary}
    source_of_savings = _source_of_savings_summary(method_summary_by_method)
    legacy_cost_summary = _cost_summary(records, build_cost, substrate_method=amortization_method)
    rag_summary = method_summary_by_method["rag"]
    full_summary = method_summary_by_method.get("canonical_full")
    comparison_summary = full_summary or next(
        (method_summary_by_method[method] for method in selected_methods if method != "rag"),
        rag_summary,
    )
    query_token_reduction_pct = float(comparison_summary["token_reduction_vs_rag_pct"])
    cumulative_rag_tokens_final = int(legacy_cost_summary.get("total_rag_query_tokens", 0))
    cumulative_substrate_total_tokens_final = int(legacy_cost_summary.get("total_substrate_tokens", 0))
    mean_rag_quality = quality_by_method["rag"]
    mean_substrate_quality = float(comparison_summary["mean_quality"])

    _write_results_csv(results_csv_path, records)
    _write_efficiency_summary_csv(efficiency_csv_path, method_summary)
    _write_efficiency_summary_tex(efficiency_tex_path, method_summary)
    write_json(
        summary_path,
        {
            "backend": backend_name,
            "model_name": backend.model_name,
            "temperature": config.temperature,
            "dry_run": args.dry_run,
            "workload_path": str(args.workload),
            "corpus_root": str(args.corpus_root),
            "substrate_dir": str(args.substrate_dir),
            "substrate_dirs": {method: str(path) for method, path in substrate_dirs.items()},
            "substrate_graph_paths": {method: str(store.path) for method, store in substrates.items()},
            "base_query_count": len(base_queries),
            "query_count": len(queries),
            "num_query_instances": len(queries),
            "query_instance_count": len(queries),
            "repeat_queries": args.repeat_queries,
            "shuffle_queries": args.shuffle_queries,
            "reuse_repeat_calls": reuse_repeat_calls,
            "executed_query_api_calls": executed_query_api_calls,
            "reused_query_records": reused_query_records,
            "query_max_retries": query_max_retries,
            "query_retry_base_sleep_sec": args.query_retry_base_sleep_sec,
            "top_k": args.top_k,
            "top_m": args.top_m,
            "methods": selected_methods,
            "results_csv": str(results_csv_path),
            "query_efficiency_summary_csv": str(efficiency_csv_path),
            "query_efficiency_summary_tex": str(efficiency_tex_path),
            "token_estimation_method": "approx_chars_div_4",
            "build_cost": {
                "build_input_tokens": build_cost.input_tokens,
                "build_output_tokens": build_cost.output_tokens,
                "build_tokens": build_cost.total_tokens,
                "build_latency_sec": build_cost.latency_sec,
                "build_api_calls": build_cost.api_calls,
                "source": build_cost.source,
            },
            "build_cost_by_method": {
                method: {
                    "build_input_tokens": cost.input_tokens,
                    "build_output_tokens": cost.output_tokens,
                    "build_tokens": cost.total_tokens,
                    "build_latency_sec": cost.latency_sec,
                    "build_api_calls": cost.api_calls,
                    "source": cost.source,
                }
                for method, cost in build_costs.items()
            },
            "substrate_build_tokens": build_cost.total_tokens,
            "amortization_substrate_method": amortization_method,
            "mean_rag_query_tokens": rag_summary["mean_input_tokens_per_query"],
            "mean_append_substrate_query_tokens": _summary_value(
                method_summary_by_method,
                "append_only",
                "mean_input_tokens_per_query",
            ),
            "mean_weak_substrate_query_tokens": _summary_value(
                method_summary_by_method,
                "canonical_weak",
                "mean_input_tokens_per_query",
            ),
            "mean_full_substrate_query_tokens": _summary_value(
                method_summary_by_method,
                "canonical_full",
                "mean_input_tokens_per_query",
            ),
            "token_reduction_append_vs_rag_pct": _summary_value(
                method_summary_by_method,
                "append_only",
                "token_reduction_vs_rag_pct",
            ),
            "token_reduction_weak_vs_rag_pct": _summary_value(
                method_summary_by_method,
                "canonical_weak",
                "token_reduction_vs_rag_pct",
            ),
            "token_reduction_full_vs_rag_pct": _summary_value(
                method_summary_by_method,
                "canonical_full",
                "token_reduction_vs_rag_pct",
            ),
            "mean_rag_total_query_tokens": legacy_cost_summary["mean_rag_query_tokens"],
            "mean_substrate_query_tokens": legacy_cost_summary["mean_substrate_query_tokens"],
            "mean_rag_input_tokens_per_query": rag_summary["mean_input_tokens_per_query"],
            "std_rag_input_tokens_per_query": rag_summary["std_input_tokens_per_query"],
            "mean_substrate_input_tokens_per_query": comparison_summary["mean_input_tokens_per_query"],
            "std_substrate_input_tokens_per_query": comparison_summary["std_input_tokens_per_query"],
            "query_token_reduction_pct": query_token_reduction_pct,
            "cumulative_rag_tokens_final": cumulative_rag_tokens_final,
            "cumulative_substrate_total_tokens_final": cumulative_substrate_total_tokens_final,
            "mean_rag_quality": mean_rag_quality,
            "mean_substrate_quality": mean_substrate_quality,
            "method_summary": method_summary,
            "cost_summary": legacy_cost_summary,
            "cost_streams": _cost_streams(cumulative_series),
            "cumulative_series": cumulative_series,
            "break_even_query_index": break_even_query_index,
            "quality_by_method": quality_by_method,
            "quality_by_group_method": quality_by_group_method,
            **source_of_savings,
        },
    )

    print(f"query_results_csv: {results_csv_path}")
    print(f"query_summary_json: {summary_path}")
    print(f"num_query_instances: {len(queries)}")
    print(f"query_instances: {len(queries)}")
    print(f"executed_query_api_calls: {executed_query_api_calls}")
    print(f"reused_query_records: {reused_query_records}")
    print(f"substrate_build_tokens: {build_cost.total_tokens}")
    print("method_summary:")
    for row in method_summary:
        method = str(row["method"])
        print(
            f"  {method}: "
            f"mean_input_tokens_per_query={float(row['mean_input_tokens_per_query']):.6f} "
            f"std_input_tokens_per_query={float(row['std_input_tokens_per_query']):.6f} "
            f"token_reduction_vs_rag_pct={float(row['token_reduction_vs_rag_pct']):.6f} "
            f"required_terms_coverage_pct={float(row['required_terms_coverage_pct']):.6f}"
        )
    print(f"query_token_reduction_pct: {query_token_reduction_pct:.6f}")
    print(
        "source_of_savings: "
        f"semantic_structuring_gain={source_of_savings['semantic_structuring_gain']:.6f} "
        f"canonicalization_gain={source_of_savings['canonicalization_gain']:.6f} "
        f"semantic_structuring_share_pct={source_of_savings['semantic_structuring_share_pct']:.6f} "
        f"canonicalization_share_pct={source_of_savings['canonicalization_share_pct']:.6f}"
    )
    print(f"cumulative_rag_tokens_final: {cumulative_rag_tokens_final}")
    print(f"cumulative_substrate_total_tokens_final: {cumulative_substrate_total_tokens_final}")
    print(
        "break_even_query_index: "
        f"{break_even_query_index if break_even_query_index is not None else 'none'}"
    )
    for method in selected_methods:
        print(f"mean_quality_{method}: {quality_by_method[method]:.6f}")
    print(f"query_efficiency_summary_csv: {efficiency_csv_path}")
    print(f"query_efficiency_summary_tex: {efficiency_tex_path}")
    return 0


def _normalize_methods(raw_methods: list[str]) -> list[str]:
    """Return unique methods in canonical reporting order."""
    raw_set = set(raw_methods)
    return [method for method in METHOD_ORDER if method in raw_set]


def _substrate_dirs_from_args(args: argparse.Namespace) -> dict[str, Path]:
    """Return substrate directories keyed by query method."""
    return {
        "append_only": args.append_substrate_dir,
        "canonical_weak": args.weak_substrate_dir,
        "canonical_full": args.full_substrate_dir or args.substrate_dir,
    }


def _load_selected_build_costs(
    substrate_dirs: dict[str, Path],
    selected_methods: list[str],
) -> tuple[dict[str, BuildCost], dict[str, dict[str, object]]]:
    """Load construction summaries for selected substrate methods."""
    build_costs: dict[str, BuildCost] = {}
    summaries: dict[str, dict[str, object]] = {}
    for method in selected_methods:
        if method not in SUBSTRATE_METHODS:
            continue
        build_cost, summary = _load_build_cost(substrate_dirs[method])
        build_costs[method] = build_cost
        summaries[method] = summary
    return build_costs, summaries


def _construction_reference_method(selected_methods: list[str]) -> str:
    """Choose the substrate construction run used for backend inference."""
    if "canonical_full" in selected_methods:
        return "canonical_full"
    for method in selected_methods:
        if method in SUBSTRATE_METHODS:
            return method
    return "rag"


def _amortization_method(selected_methods: list[str]) -> str | None:
    """Choose the substrate method for optional build-plus-query amortization."""
    if "canonical_full" in selected_methods:
        return "canonical_full"
    for method in selected_methods:
        if method in SUBSTRATE_METHODS:
            return method
    return None


def _load_workload(path: Path, *, limit: int | None) -> list[BaseQuerySpec]:
    """Load and validate the query workload file."""
    if not path.exists():
        raise SystemExit(f"Missing query workload file: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid query workload JSON: {path}") from exc

    entries = payload.get("queries") if isinstance(payload, dict) else payload
    if not isinstance(entries, list):
        raise SystemExit(f"Query workload must be a JSON list or object with a queries list: {path}")
    if limit is not None:
        entries = entries[:limit]

    queries: list[BaseQuerySpec] = []
    seen_ids: set[str] = set()
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise SystemExit(f"Query workload entry {index} is not an object.")
        query_id = _required_string(entry, "query_id", index)
        query_text = _required_string(entry, "query", index)
        raw_group = _required_string(entry, "group", index).strip().lower()
        group = GROUP_ALIASES.get(raw_group)
        if group is None:
            allowed = "|".join(sorted({"core", "paraphrase", "updates", "boundary"}))
            raise SystemExit(f"Query {query_id} has invalid group {raw_group!r}; expected {allowed}.")
        required_terms = _string_list(entry.get("required_terms"), "required_terms", index, required=True)
        required_unit_ids = _string_list(entry.get("required_unit_ids", []), "required_unit_ids", index)
        if query_id in seen_ids:
            raise SystemExit(f"Duplicate query_id in workload: {query_id}")
        seen_ids.add(query_id)
        queries.append(
            BaseQuerySpec(
                query_id=query_id,
                query=query_text,
                group=group,
                required_terms=required_terms,
                required_unit_ids=required_unit_ids,
            )
        )

    if not queries:
        raise SystemExit(f"Query workload contains no queries: {path}")
    return queries


def _expand_query_workload(
    base_queries: list[BaseQuerySpec],
    *,
    repeat_count: int,
    shuffle_queries: bool,
) -> list[QueryInstance]:
    """Expand base queries into stable repeated instances."""
    instances: list[QueryInstance] = []
    for repeat_index in range(1, repeat_count + 1):
        for base_query in base_queries:
            instances.append(
                QueryInstance(
                    query_instance_id=f"{base_query.query_id}_r{repeat_index:03d}",
                    base_query_id=base_query.query_id,
                    repeat_index=repeat_index,
                    query=base_query.query,
                    group=base_query.group,
                    required_terms=list(base_query.required_terms),
                    required_unit_ids=list(base_query.required_unit_ids),
                )
            )
    if shuffle_queries:
        rng = random.Random(0)
        rng.shuffle(instances)
    return instances


def _load_controlled_corpus(corpus_root: Path) -> list[CorpusDocument]:
    """Load controlled corpus documents in manifest order."""
    manifest_path = corpus_root / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Controlled corpus manifest is missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Controlled corpus manifest is invalid JSON: {manifest_path}") from exc
    if not isinstance(manifest, list):
        raise SystemExit(f"Controlled corpus manifest must be a JSON list: {manifest_path}")

    documents: list[CorpusDocument] = []
    for index, entry in enumerate(manifest, start=1):
        if not isinstance(entry, dict):
            raise SystemExit(f"Manifest entry {index} is not an object.")
        filename = _required_string(entry, "filename", index)
        raw_group = _required_string(entry, "group", index).strip().lower()
        group = GROUP_ALIASES.get(raw_group)
        if group is None:
            raise SystemExit(f"Manifest entry {index} has invalid group: {raw_group}")
        path = corpus_root / filename
        if not path.exists():
            raise SystemExit(f"Controlled corpus file listed in manifest does not exist: {path}")
        documents.append(
            CorpusDocument(
                document_id=path.stem,
                group=group,
                path=path,
                text=path.read_text(encoding="utf-8").strip(),
            )
        )

    if not documents:
        raise SystemExit(f"Controlled corpus contains no documents: {manifest_path}")
    return documents


def _load_substrate(substrate_dir: Path) -> SubstrateStore:
    """Load canonical substrate graph artifacts, failing loudly when missing."""
    if not substrate_dir.exists():
        raise SystemExit(f"Substrate output directory is missing: {substrate_dir}")
    graph_path = substrate_dir / "global_canonical_graph.json"
    if not graph_path.exists():
        graph_path = substrate_dir / "global_graph.json"
    if not graph_path.exists():
        raise SystemExit(
            "Substrate graph files are missing. Expected global_canonical_graph.json "
            f"or global_graph.json under {substrate_dir}."
        )
    try:
        payload = json.loads(graph_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Substrate graph is invalid JSON: {graph_path}") from exc

    raw_nodes = payload.get("nodes")
    raw_edges = payload.get("links")
    if not isinstance(raw_nodes, list):
        raise SystemExit(f"Substrate graph has no nodes list: {graph_path}")
    if not isinstance(raw_edges, list):
        raise SystemExit(f"Substrate graph has no links list: {graph_path}")

    nodes: dict[str, SubstrateNode] = {}
    for index, node in enumerate(raw_nodes, start=1):
        if not isinstance(node, dict):
            raise SystemExit(f"Substrate node {index} is not an object: {graph_path}")
        node_id = _node_id(node)
        nodes[node_id] = SubstrateNode(
            node_id=node_id,
            label=str(node.get("label", "")),
            canonical_text=str(node.get("canonical_text", "")),
            description=str(node.get("description", "")),
            unit_type=str(node.get("unit_type", "")),
        )

    edges: list[SubstrateEdge] = []
    for index, edge in enumerate(raw_edges, start=1):
        if not isinstance(edge, dict):
            raise SystemExit(f"Substrate edge {index} is not an object: {graph_path}")
        source = str(edge.get("source", ""))
        target = str(edge.get("target", ""))
        if not source or not target:
            raise SystemExit(f"Substrate edge {index} is missing source or target: {graph_path}")
        edges.append(
            SubstrateEdge(
                source=source,
                target=target,
                relation_type=str(edge.get("relation_type", edge.get("key", ""))),
            )
        )

    if not nodes:
        raise SystemExit(f"Substrate graph contains no nodes: {graph_path}")
    return SubstrateStore(path=graph_path, nodes=nodes, edges=edges)


def _load_build_cost(substrate_dir: Path) -> tuple[BuildCost, dict[str, object]]:
    """Load construction prompt profile totals from the substrate run summary."""
    summary_path = substrate_dir / "summary.json"
    if not summary_path.exists():
        raise SystemExit(f"Missing substrate construction summary: {summary_path}")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid substrate construction summary JSON: {summary_path}") from exc
    if not isinstance(summary, dict):
        raise SystemExit(f"Substrate construction summary must be a JSON object: {summary_path}")

    profile = summary.get("prompt_profile_summary")
    if not isinstance(profile, dict):
        raise SystemExit(f"Missing prompt_profile_summary in substrate construction summary: {summary_path}")

    return (
        BuildCost(
            input_tokens=int(_required_profile_number(profile, "total_prompt_tokens_est", summary_path)),
            output_tokens=int(_required_profile_number(profile, "total_response_tokens_est", summary_path)),
            latency_sec=float(_required_profile_number(profile, "total_latency_sec", summary_path)),
            api_calls=int(_required_profile_number(profile, "total_api_calls", summary_path)),
            source=str(summary_path),
        ),
        summary,
    )


def _retrieve_raw_context(query: QueryInstance, corpus: list[CorpusDocument], *, top_k: int) -> RetrievedContext:
    """Retrieve top-k raw documents using deterministic lexical scoring."""
    scored: list[tuple[float, CorpusDocument]] = []
    for document in corpus:
        text = f"{document.document_id} {document.group} {document.text}"
        scored.append((_lexical_score(query.query, text), document))
    scored.sort(key=lambda item: (-item[0], item[1].document_id))

    items: list[dict[str, str]] = []
    item_ids: list[str] = []
    for score, document in scored[:top_k]:
        item_ids.append(document.document_id)
        items.append(
            {
                "id": document.document_id,
                "kind": "raw_document",
                "group": document.group,
                "source": str(document.path),
                "score": f"{score:.6f}",
                "text": document.text,
            }
        )
    return RetrievedContext(items=items, item_ids=item_ids)


def _retrieve_substrate_context(query: QueryInstance, substrate: SubstrateStore, *, top_m: int) -> RetrievedContext:
    """Retrieve top-m canonical nodes and adjacent canonical edges from the substrate."""
    required_ids = set(query.required_unit_ids)
    node_scores: dict[str, float] = {}
    for node_id, node in substrate.nodes.items():
        score = _lexical_score(query.query, _node_text(node))
        if node_id in required_ids:
            score += 1000.0
        node_scores[node_id] = score

    selected_node_ids = [
        node_id
        for node_id, _score in sorted(
            node_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )[:top_m]
    ]
    selected_set = set(selected_node_ids)
    items: list[dict[str, str]] = []
    item_ids: list[str] = []

    for node_id in selected_node_ids:
        node = substrate.nodes[node_id]
        item_ids.append(f"node:{node_id}")
        items.append(
            {
                "id": f"node:{node_id}",
                "kind": "canonical_node",
                "score": f"{node_scores[node_id]:.6f}",
                "text": _format_node_context(node),
            }
        )

    edge_candidates: list[tuple[float, SubstrateEdge]] = []
    for edge in substrate.edges:
        if edge.source not in substrate.nodes or edge.target not in substrate.nodes:
            continue
        edge_text = _edge_text(edge, substrate.nodes)
        edge_score = _lexical_score(query.query, edge_text)
        if edge.source in selected_set or edge.target in selected_set:
            edge_score += node_scores.get(edge.source, 0.0) + node_scores.get(edge.target, 0.0)
        if edge_score > 0 or edge.source in selected_set or edge.target in selected_set:
            edge_candidates.append((edge_score, edge))
    edge_candidates.sort(key=lambda item: (-item[0], item[1].source, item[1].target, item[1].relation_type))

    for score, edge in edge_candidates[:top_m]:
        edge_id = f"edge:{edge.source}->{edge.target}:{edge.relation_type}"
        item_ids.append(edge_id)
        items.append(
            {
                "id": edge_id,
                "kind": "canonical_edge",
                "score": f"{score:.6f}",
                "text": _format_edge_context(edge, substrate.nodes),
            }
        )
    return RetrievedContext(items=items, item_ids=item_ids)


def _answer_query(
    *,
    backend: LLMBackend,
    prompt_template: str,
    query: QueryInstance,
    query_index: int,
    method: str,
    context_type: str,
    context: RetrievedContext,
    output_dir: Path,
    dry_run: bool,
    query_max_retries: int,
    retry_base_sleep_sec: float,
) -> dict[str, object]:
    """Answer one query with one method and return a normalized metrics row."""
    prompt = _build_answer_prompt(prompt_template, query, context_type, context.items)
    call_dir = ensure_directory(output_dir / "calls" / method / query.query_instance_id)

    if dry_run:
        started_at = time.perf_counter()
        answer = _dry_run_answer(query, context.items)
        latency_sec = round(time.perf_counter() - started_at, 6)
        input_tokens = estimate_token_count(prompt)
        output_tokens = estimate_token_count(answer)
        api_calls = 0
        (call_dir / "dry_run_prompt.txt").write_text(prompt, encoding="utf-8")
        (call_dir / "dry_run_answer.json").write_text(
            json.dumps({"answer": answer}, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    else:
        profiler = BackendCallProfiler(document_id=f"{query.query_instance_id}_{method}", output_dir=call_dir)
        backend.set_profiler(profiler)
        try:
            result = _generate_with_retries(
                backend=backend,
                prompt=prompt,
                output_dir=call_dir,
                query=query,
                method=method,
                max_retries=query_max_retries,
                base_sleep_sec=retry_base_sleep_sec,
            )
        finally:
            aggregate = profiler.flush()
            backend.set_profiler(None)
        answer = _extract_answer(result.structured_payload, result.raw_text)
        input_tokens = aggregate.total_prompt_tokens_est
        output_tokens = aggregate.total_response_tokens_est
        latency_sec = aggregate.total_latency_sec
        api_calls = aggregate.total_api_calls

    quality_score, missing_terms = _quality_score(answer, query.required_terms)
    return {
        "query_index": query_index,
        "query_id": query.query_instance_id,
        "query_instance_id": query.query_instance_id,
        "base_query_id": query.base_query_id,
        "repeat_index": query.repeat_index,
        "group": query.group,
        "method": method,
        "query": query.query,
        "retrieved_items": json.dumps(context.item_ids, ensure_ascii=False),
        "retrieved_items_count": len(context.item_ids),
        "input_tokens_est": input_tokens,
        "output_tokens_est": output_tokens,
        "query_tokens_est": input_tokens + output_tokens,
        "latency_sec": latency_sec,
        "api_calls": api_calls,
        "estimated_from_reused_call": False,
        "answer": answer,
        "quality_score": quality_score,
        "required_terms_coverage": quality_score,
        "missing_terms": json.dumps(missing_terms, ensure_ascii=False),
    }


def _answer_or_reuse_query(
    *,
    cache: dict[tuple[str, str], dict[str, object]],
    reuse_repeat_calls: bool,
    backend: LLMBackend,
    prompt_template: str,
    query: QueryInstance,
    query_index: int,
    method: str,
    context_type: str,
    context: RetrievedContext,
    output_dir: Path,
    dry_run: bool,
    query_max_retries: int,
    retry_base_sleep_sec: float,
) -> dict[str, object]:
    """Answer a query or synthesize repeated instances from a prior base query call."""
    cache_key = (query.base_query_id, method)
    if reuse_repeat_calls and cache_key in cache:
        return _reuse_answer_record(
            cached_record=cache[cache_key],
            query=query,
            query_index=query_index,
            context=context,
        )

    record = _answer_query(
        backend=backend,
        prompt_template=prompt_template,
        query=query,
        query_index=query_index,
        method=method,
        context_type=context_type,
        context=context,
        output_dir=output_dir,
        dry_run=dry_run,
        query_max_retries=query_max_retries,
        retry_base_sleep_sec=retry_base_sleep_sec,
    )
    if reuse_repeat_calls:
        cache[cache_key] = record
    return record


def _reuse_answer_record(
    *,
    cached_record: dict[str, object],
    query: QueryInstance,
    query_index: int,
    context: RetrievedContext,
) -> dict[str, object]:
    """Build a repeated-instance row from one executed base query call."""
    answer = str(cached_record["answer"])
    quality_score, missing_terms = _quality_score(answer, query.required_terms)
    input_tokens = int(cached_record["input_tokens_est"])
    output_tokens = int(cached_record["output_tokens_est"])
    return {
        "query_index": query_index,
        "query_id": query.query_instance_id,
        "query_instance_id": query.query_instance_id,
        "base_query_id": query.base_query_id,
        "repeat_index": query.repeat_index,
        "group": query.group,
        "method": cached_record["method"],
        "query": query.query,
        "retrieved_items": json.dumps(context.item_ids, ensure_ascii=False),
        "retrieved_items_count": len(context.item_ids),
        "input_tokens_est": input_tokens,
        "output_tokens_est": output_tokens,
        "query_tokens_est": input_tokens + output_tokens,
        "latency_sec": 0.0,
        "api_calls": 0,
        "estimated_from_reused_call": True,
        "answer": answer,
        "quality_score": quality_score,
        "required_terms_coverage": quality_score,
        "missing_terms": json.dumps(missing_terms, ensure_ascii=False),
    }


def _build_answer_prompt(
    prompt_template: str,
    query: QueryInstance,
    context_type: str,
    context_items: list[dict[str, str]],
) -> str:
    """Create one prompt from the shared query-answering prompt template."""
    payload = {
        "query_instance_id": query.query_instance_id,
        "base_query_id": query.base_query_id,
        "repeat_index": query.repeat_index,
        "query": query.query,
        "group": query.group,
        "context_type": context_type,
        "context_items": context_items,
    }
    return (
        f"{prompt_template.strip()}\n\n"
        "Input:\n"
        f"{json.dumps(payload, indent=2, ensure_ascii=False)}"
    )


def _dry_run_answer(query: QueryInstance, context_items: list[dict[str, str]]) -> str:
    """Return a deterministic extractive answer for local validation only."""
    query_terms = set(_tokens(query.query))
    sentence_candidates: list[tuple[int, str]] = []
    for item in context_items:
        for sentence in _sentences(item.get("text", "")):
            score = sum(1 for token in _tokens(sentence) if token in query_terms)
            if score:
                sentence_candidates.append((score, sentence))
    if not sentence_candidates:
        text = context_items[0].get("text", "") if context_items else ""
        return text[:600] if text else "No context was retrieved."
    sentence_candidates.sort(key=lambda item: (-item[0], item[1]))
    selected: list[str] = []
    for _score, sentence in sentence_candidates:
        if sentence not in selected:
            selected.append(sentence)
        if len(selected) >= 3:
            break
    return " ".join(selected)


def _generate_with_retries(
    *,
    backend: LLMBackend,
    prompt: str,
    output_dir: Path,
    query: QueryInstance,
    method: str,
    max_retries: int,
    base_sleep_sec: float,
) -> BackendResult:
    """Run one backend query call with retry for transient transport failures."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return backend.generate(prompt, output_dir=output_dir)
        except Exception as exc:
            if attempt >= max_retries + 1 or not _is_retryable_backend_error(exc):
                raise
            sleep_sec = min(30.0, base_sleep_sec * (2 ** (attempt - 1)))
            print(
                "retrying_backend_call: "
                f"query_instance_id={query.query_instance_id} "
                f"method={method} "
                f"next_attempt={attempt + 1} "
                f"max_attempts={max_retries + 1} "
                f"sleep_sec={sleep_sec:.2f} "
                f"error={exc}"
            )
            if sleep_sec > 0:
                time.sleep(sleep_sec)


def _is_retryable_backend_error(exc: Exception) -> bool:
    """Classify transient backend errors without masking configuration failures."""
    message = str(exc).casefold()
    non_retryable_markers = [
        "missing required environment variable",
        "401 unauthorized",
        "invalid_api_key",
        "incorrect api key",
    ]
    if any(marker in message for marker in non_retryable_markers):
        return False
    retryable_markers = [
        "api connection failed",
        "connection",
        "timeout",
        "timed out",
        "ssl",
        "tls",
        "eof",
        "temporarily unavailable",
        "rate limit",
        "429",
        "502",
        "503",
        "504",
    ]
    return any(marker in message for marker in retryable_markers)


def _extract_answer(payload: dict[str, Any], raw_text: str) -> str:
    """Extract the answer string from a generic JSON backend response."""
    answer = payload.get("answer")
    if isinstance(answer, str) and answer.strip():
        return answer.strip()
    raw_answer = payload.get("raw_text")
    if isinstance(raw_answer, str) and raw_answer.strip():
        return raw_answer.strip()
    return raw_text.strip()


def _quality_score(answer: str, required_terms: list[str]) -> tuple[float, list[str]]:
    """Score answer quality by required-term coverage, case-insensitive."""
    if not required_terms:
        return 1.0, []
    lower_answer = answer.casefold()
    missing = [term for term in required_terms if term.casefold() not in lower_answer]
    score = (len(required_terms) - len(missing)) / len(required_terms)
    return round(score, 6), missing


def _compute_cumulative_series(
    records: list[dict[str, object]],
    queries: list[QueryInstance],
    build_cost: BuildCost,
    *,
    substrate_method: str | None,
) -> tuple[list[dict[str, object]], int | None]:
    """Compute cumulative and amortized token costs over the workload."""
    if substrate_method is None:
        return [], None
    by_key = {(str(row["query_instance_id"]), str(row["method"])): row for row in records}
    cumulative_rag_query_tokens = 0
    cumulative_substrate_query_tokens = 0
    cumulative_rag_quality = 0.0
    cumulative_substrate_quality = 0.0
    break_even_query_index: int | None = None
    series: list[dict[str, object]] = []

    for query_index, query in enumerate(queries, start=1):
        rag = by_key[(query.query_instance_id, "rag")]
        substrate = by_key[(query.query_instance_id, substrate_method)]
        cumulative_rag_query_tokens += int(rag["query_tokens_est"])
        cumulative_substrate_query_tokens += int(substrate["query_tokens_est"])
        cumulative_substrate_total_tokens = build_cost.total_tokens + cumulative_substrate_query_tokens
        cumulative_rag_quality += float(rag["quality_score"])
        cumulative_substrate_quality += float(substrate["quality_score"])

        if break_even_query_index is None and cumulative_substrate_total_tokens <= cumulative_rag_query_tokens:
            break_even_query_index = query_index

        series.append(
            {
                "query_index": query_index,
                "query_instance_id": query.query_instance_id,
                "base_query_id": query.base_query_id,
                "repeat_index": query.repeat_index,
                "substrate_method": substrate_method,
                "rag_query_tokens": cumulative_rag_query_tokens,
                "substrate_query_tokens": cumulative_substrate_query_tokens,
                "substrate_total_tokens": cumulative_substrate_total_tokens,
                "cumulative_rag_tokens": cumulative_rag_query_tokens,
                "cumulative_rag_query_tokens": cumulative_rag_query_tokens,
                "cumulative_substrate_query_tokens": cumulative_substrate_query_tokens,
                "cumulative_substrate_total_tokens": cumulative_substrate_total_tokens,
                "avg_rag_query_tokens_per_query": round(cumulative_rag_query_tokens / query_index, 6),
                "avg_substrate_query_tokens_per_query": round(cumulative_substrate_query_tokens / query_index, 6),
                "avg_rag_tokens_per_query": round(cumulative_rag_query_tokens / query_index, 6),
                "avg_substrate_total_tokens_per_query": round(
                    cumulative_substrate_total_tokens / query_index,
                    6,
                ),
                "running_mean_quality_rag": round(cumulative_rag_quality / query_index, 6),
                "running_mean_quality_substrate": round(cumulative_substrate_quality / query_index, 6),
            }
        )
    return series, break_even_query_index


def _cost_summary(
    records: list[dict[str, object]],
    build_cost: BuildCost,
    *,
    substrate_method: str | None,
) -> dict[str, float | int | str | None]:
    """Compute separated query-time and amortized cost metrics."""
    rag_tokens = [int(record["query_tokens_est"]) for record in records if record["method"] == "rag"]
    substrate_tokens = [
        int(record["query_tokens_est"])
        for record in records
        if substrate_method is not None and record["method"] == substrate_method
    ]
    if not rag_tokens:
        raise SystemExit("Cannot compute cost summary without rag records.")
    mean_rag_query_tokens = mean(rag_tokens)
    mean_substrate_query_tokens = mean(substrate_tokens) if substrate_tokens else 0.0
    reduction_pct = (
        (mean_rag_query_tokens - mean_substrate_query_tokens) / mean_rag_query_tokens * 100.0
        if mean_rag_query_tokens and substrate_tokens
        else 0.0
    )
    return {
        "substrate_method": substrate_method,
        "substrate_build_tokens": build_cost.total_tokens,
        "mean_rag_query_tokens": round(mean_rag_query_tokens, 6),
        "mean_substrate_query_tokens": round(mean_substrate_query_tokens, 6),
        "query_token_reduction_pct": round(reduction_pct, 6),
        "total_rag_query_tokens": sum(rag_tokens),
        "total_substrate_query_tokens": sum(substrate_tokens),
        "total_substrate_tokens": build_cost.total_tokens + sum(substrate_tokens),
    }


def _cost_streams(cumulative_series: list[dict[str, object]]) -> dict[str, list[int]]:
    """Return explicit cumulative cost streams for the summary JSON."""
    if not cumulative_series:
        return {
            "rag_query_tokens": [],
            "substrate_query_tokens": [],
            "substrate_total_tokens": [],
        }
    return {
        "rag_query_tokens": [int(row["rag_query_tokens"]) for row in cumulative_series],
        "substrate_query_tokens": [int(row["substrate_query_tokens"]) for row in cumulative_series],
        "substrate_total_tokens": [int(row["substrate_total_tokens"]) for row in cumulative_series],
    }


def _quality_by_method(records: list[dict[str, object]], selected_methods: list[str]) -> dict[str, float]:
    """Compute mean quality by method."""
    values: dict[str, list[float]] = {method: [] for method in selected_methods}
    for record in records:
        values[str(record["method"])].append(float(record["quality_score"]))
    return {method: round(mean(scores), 6) if scores else 0.0 for method, scores in values.items()}


def _quality_by_group_method(
    records: list[dict[str, object]],
    selected_methods: list[str],
) -> list[dict[str, object]]:
    """Compute mean quality by workload group and method."""
    grouped: dict[tuple[str, str], list[float]] = {}
    for record in records:
        key = (str(record["group"]), str(record["method"]))
        grouped.setdefault(key, []).append(float(record["quality_score"]))
    rows: list[dict[str, object]] = []
    for group in ["core", "paraphrase", "updates", "boundary"]:
        for method in selected_methods:
            values = grouped.get((group, method), [])
            rows.append(
                {
                    "group": group,
                    "method": method,
                    "mean_quality": round(mean(values), 6) if values else 0.0,
                    "query_count": len(values),
                }
            )
    return rows


def _method_efficiency_summary(
    records: list[dict[str, object]],
    selected_methods: list[str],
) -> list[dict[str, object]]:
    """Compute query-time efficiency statistics for each method."""
    by_method: dict[str, list[dict[str, object]]] = {
        method: [record for record in records if record["method"] == method]
        for method in selected_methods
    }
    rag_rows = by_method.get("rag", [])
    if not rag_rows:
        raise SystemExit("Cannot compute method summaries without rag records.")
    mean_rag_input_tokens = mean(int(row["input_tokens_est"]) for row in rag_rows)

    rows: list[dict[str, object]] = []
    for method in selected_methods:
        method_rows = by_method.get(method, [])
        if not method_rows:
            raise SystemExit(f"No records for method: {method}")
        input_tokens = [int(row["input_tokens_est"]) for row in method_rows]
        mean_input_tokens = mean(input_tokens)
        std_input_tokens = stdev(input_tokens) if len(input_tokens) > 1 else 0.0
        mean_retrieved_items = mean(int(row["retrieved_items_count"]) for row in method_rows)
        mean_quality = mean(float(row["required_terms_coverage"]) for row in method_rows)
        reduction_pct = (
            (mean_rag_input_tokens - mean_input_tokens) / mean_rag_input_tokens * 100.0
            if mean_rag_input_tokens
            else 0.0
        )
        rows.append(
            {
                "method": method,
                "query_count": len(method_rows),
                "mean_input_tokens_per_query": round(mean_input_tokens, 6),
                "std_input_tokens_per_query": round(std_input_tokens, 6),
                "mean_retrieved_items": round(mean_retrieved_items, 6),
                "mean_quality": round(mean_quality, 6),
                "required_terms_coverage_pct": round(mean_quality * 100.0, 6),
                "token_reduction_vs_rag_pct": round(reduction_pct, 6),
            }
        )
    return rows


def _validate_method_alignment(
    records: list[dict[str, object]],
    queries: list[QueryInstance],
    selected_methods: list[str],
) -> None:
    """Ensure all selected methods ran over the exact same query set."""
    expected_ids = [query.query_instance_id for query in queries]
    for method in selected_methods:
        actual_ids = [str(row["query_instance_id"]) for row in records if row["method"] == method]
        if actual_ids != expected_ids:
            raise SystemExit(f"{method} query set/order mismatch: {actual_ids} != {expected_ids}")


def _validate_distinct_input_token_counts(
    records: list[dict[str, object]],
    selected_methods: list[str],
) -> None:
    """Fail when every method reports the exact same input-token sequence."""
    if len(selected_methods) <= 1:
        return
    sequences: list[tuple[int, ...]] = []
    for method in selected_methods:
        values = tuple(int(row["input_tokens_est"]) for row in records if row["method"] == method)
        if values:
            sequences.append(values)
    if len(sequences) > 1 and len(set(sequences)) == 1:
        raise SystemExit(
            "All selected methods returned identical input token counts; "
            "query-time context comparison is not informative."
        )


def _source_of_savings_summary(method_summary_by_method: dict[str, dict[str, object]]) -> dict[str, float]:
    """Compute a simple decomposition of query-context token savings."""
    rag_mean = _summary_value(method_summary_by_method, "rag", "mean_input_tokens_per_query")
    append_mean = _summary_value(method_summary_by_method, "append_only", "mean_input_tokens_per_query")
    full_mean = _summary_value(method_summary_by_method, "canonical_full", "mean_input_tokens_per_query")
    semantic_structuring_gain = rag_mean - append_mean
    canonicalization_gain = append_mean - full_mean
    total_gain = rag_mean - full_mean
    semantic_share = semantic_structuring_gain / total_gain * 100.0 if total_gain else 0.0
    canonical_share = canonicalization_gain / total_gain * 100.0 if total_gain else 0.0
    return {
        "semantic_structuring_gain": round(semantic_structuring_gain, 6),
        "canonicalization_gain": round(canonicalization_gain, 6),
        "total_gain": round(total_gain, 6),
        "semantic_structuring_share_pct": round(semantic_share, 6),
        "canonicalization_share_pct": round(canonical_share, 6),
    }


def _summary_value(
    method_summary_by_method: dict[str, dict[str, object]],
    method: str,
    field: str,
) -> float:
    """Read a numeric method summary value with zero fallback for unselected methods."""
    row = method_summary_by_method.get(method)
    if row is None:
        return 0.0
    value = row.get(field, 0.0)
    if isinstance(value, (int, float)):
        return float(value)
    raise SystemExit(f"Method summary field {field!r} for {method!r} is not numeric: {value!r}")


def _write_results_csv(path: Path, records: list[dict[str, object]]) -> None:
    """Write per-query method records to CSV."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDNAMES)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record[field] for field in RESULT_FIELDNAMES})


EFFICIENCY_FIELDNAMES = [
    "method",
    "mean_input_tokens_per_query",
    "std_input_tokens_per_query",
    "token_reduction_vs_rag_pct",
    "mean_quality",
    "required_terms_coverage_pct",
]


def _write_efficiency_summary_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write per-method query efficiency summary metrics."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EFFICIENCY_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in EFFICIENCY_FIELDNAMES})


def _write_efficiency_summary_tex(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a compact LaTeX table for per-method query efficiency."""
    lines = [
        "\\begin{tabular}{lrrr}",
        "\\hline",
        (
            "Method & Avg. Input Tokens/Query & "
            "Token Reduction vs RAG (\\%) & Required-Term Coverage (\\%) \\\\"
        ),
        "\\hline",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    _latex_escape(_method_label(str(row["method"]))),
                    f"{float(row['mean_input_tokens_per_query']):.1f}",
                    f"{float(row['token_reduction_vs_rag_pct']):.1f}",
                    f"{float(row['required_terms_coverage_pct']):.1f}",
                ]
            )
            + " \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _latex_escape(value: str) -> str:
    """Escape the small subset of characters used in method names."""
    return value.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%")


def _method_label(method: str) -> str:
    """Return a paper-table method label."""
    labels = {
        "rag": "Stateless RAG",
        "append_only": "Append-only substrate",
        "canonical_weak": "Weak canonical substrate",
        "canonical_full": "Full canonical substrate",
    }
    return labels.get(method, method)


def _guard_output_paths(paths: list[Path], *, overwrite: bool) -> None:
    """Prevent silent replacement of existing experiment outputs."""
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        joined = "\n".join(str(path) for path in existing)
        raise SystemExit(f"Refusing to overwrite existing outputs without --overwrite:\n{joined}")


def _lexical_score(query: str, candidate: str) -> float:
    """Score a candidate by deterministic query-token overlap and phrase matches."""
    query_tokens = [token for token in _tokens(query) if token not in STOPWORDS]
    if not query_tokens:
        query_tokens = _tokens(query)
    candidate_tokens = _tokens(candidate)
    if not candidate_tokens:
        return 0.0
    candidate_counts: dict[str, int] = {}
    for token in candidate_tokens:
        candidate_counts[token] = candidate_counts.get(token, 0) + 1
    score = float(sum(candidate_counts.get(token, 0) for token in query_tokens))
    candidate_lower = candidate.casefold()
    for phrase in _query_phrases(query):
        if phrase in candidate_lower:
            score += 2.0
    return score


def _query_phrases(query: str) -> list[str]:
    """Return deterministic two- and three-token query phrases."""
    tokens = [token for token in _tokens(query) if token not in STOPWORDS]
    phrases: list[str] = []
    for size in (2, 3):
        for index in range(0, max(0, len(tokens) - size + 1)):
            phrases.append(" ".join(tokens[index : index + size]))
    return phrases


def _tokens(text: str) -> list[str]:
    """Tokenize text for deterministic lexical matching."""
    return TOKEN_PATTERN.findall(text.casefold())


def _sentences(text: str) -> list[str]:
    """Split short controlled-corpus text into simple sentence candidates."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


def _node_text(node: SubstrateNode) -> str:
    """Return searchable text for one substrate node."""
    return " ".join([node.node_id, node.label, node.canonical_text, node.description, node.unit_type])


def _edge_text(edge: SubstrateEdge, nodes: dict[str, SubstrateNode]) -> str:
    """Return searchable text for one substrate edge."""
    source = nodes[edge.source]
    target = nodes[edge.target]
    return " ".join(
        [
            edge.source,
            edge.target,
            edge.relation_type,
            source.label,
            source.canonical_text,
            target.label,
            target.canonical_text,
        ]
    )


def _format_node_context(node: SubstrateNode) -> str:
    """Format one canonical node for the QA prompt."""
    return (
        f"{node.node_id} [{node.unit_type}] {node.label}: "
        f"{node.canonical_text}. {node.description}"
    ).strip()


def _format_edge_context(edge: SubstrateEdge, nodes: dict[str, SubstrateNode]) -> str:
    """Format one canonical edge for the QA prompt."""
    source = nodes[edge.source]
    target = nodes[edge.target]
    return (
        f"{edge.source} -{edge.relation_type}-> {edge.target}: "
        f"{source.canonical_text} {edge.relation_type} {target.canonical_text}."
    )


def _node_id(node: dict[str, object]) -> str:
    """Read a node-link node id with explicit failure on invalid values."""
    value = node.get("id")
    if value is None:
        value = node.get("node_id")
    if value is None:
        raise SystemExit(f"Substrate node is missing id: {node}")
    return str(value)


def _required_string(entry: dict[str, object], field: str, index: int) -> str:
    """Read a required non-empty string field from a JSON object."""
    value = entry.get(field)
    if not isinstance(value, str) or not value.strip():
        raise SystemExit(f"Entry {index} is missing a valid {field!r} string.")
    return value.strip()


def _string_list(value: object, field: str, index: int, *, required: bool = False) -> list[str]:
    """Read a JSON list of strings with explicit validation."""
    if value is None:
        if required:
            raise SystemExit(f"Entry {index} is missing required list field {field!r}.")
        return []
    if not isinstance(value, list):
        raise SystemExit(f"Entry {index} field {field!r} must be a list of strings.")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise SystemExit(f"Entry {index} field {field!r} contains a non-string item.")
        stripped = item.strip()
        if stripped:
            result.append(stripped)
    return result


def _optional_str(value: object) -> str | None:
    """Return a stripped string for optional JSON values."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _parse_bool(value: str) -> bool:
    """Parse a CLI boolean encoded as false/true."""
    if value == "true":
        return True
    if value == "false":
        return False
    raise SystemExit(f"Expected false or true, got: {value}")


def _required_profile_number(profile: dict[str, object], field: str, source_path: Path) -> int | float:
    """Read a required numeric construction-profile field."""
    value = profile.get(field)
    if not isinstance(value, (int, float)):
        raise SystemExit(f"prompt_profile_summary is missing numeric field {field!r}: {source_path}")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
