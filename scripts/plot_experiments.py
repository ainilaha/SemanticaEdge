"""Generate paper-oriented comparison figures from completed experiment summaries.

Example:
python3 scripts/plot_experiments.py \
  --full-summary outputs/qwen-max/canonical_full/summary.json \
  --weak-summary outputs/qwen-max/canonical_weak/summary.json \
  --append-summary outputs/qwen-max/append_only/summary.json \
  --output-dir outputs/figures
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.output_paths import legacy_run_summary_candidates

FIGURE_SIZE = (5, 4)
AXIS_LABEL_SIZE = 11
TICK_LABEL_SIZE = 9
LEGEND_SIZE = 8
LINE_WIDTH = 1.5
MARK_EVERY = 5
GRID_ALPHA = 0.22
REPEAT_BOUNDARY_COLOR = "0.78"
REPEAT_BOUNDARY_WIDTH = 0.6
BAR_EDGE_WIDTH = 0.8
GROUP_ORDER = [
    "group_a_core",
    "group_b_paraphrase",
    "group_c_updates",
    "group_d_boundary",
]
GROUP_LABELS = {
    "group_a_core": "Core",
    "group_b_paraphrase": "Paraphrase",
    "group_c_updates": "Updates",
    "group_d_boundary": "Boundary",
}
CONDITION_LABELS = {
    "full": "Full",
    "weak": "Weak",
    "append": "Append-only",
}
CONDITION_HATCHES = {
    "full": "//",
    "weak": "\\\\",
    "append": "..",
}
SERIES_MARKERS = {
    "full": "o",
    "weak": "s",
    "append": "^",
}
SERIES_LINESTYLES = {
    "full": "-",
    "weak": "--",
    "append": ":",
}


@dataclass(slots=True)
class StepRecord:
    """Normalized per-step metrics for one experiment condition."""

    step_index: int
    repeat_index: int
    document_id: str
    group: str
    units: int
    new_nodes: int
    reused_nodes: int
    new_edges: int
    provenance_new_records: int
    total_nodes: int
    total_edges: int
    reuse_ratio: float
    compression_ratio: float
    canonical_density: float


@dataclass(slots=True)
class ConditionSummary:
    """Loaded summary with normalized records for plotting and comparison."""

    name: str
    label: str
    path: Path
    summary: dict[str, object]
    records: list[StepRecord]


@dataclass(slots=True)
class GroupAggregate:
    """Aggregated group-level metrics for one condition."""

    mean_reuse_ratio: float
    mean_compression_ratio: float
    mean_new_edges: float
    mean_provenance: float


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for paper-oriented experiment plotting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-summary", type=Path, default=Path("outputs/qwen-max/canonical_full/summary.json"))
    parser.add_argument("--weak-summary", type=Path, default=Path("outputs/qwen-max/canonical_weak/summary.json"))
    parser.add_argument("--append-summary", type=Path, default=Path("outputs/qwen-max/append_only/summary.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures"))
    return parser


def main() -> int:
    """Generate the simplified main-paper and supplementary figure set."""
    plt.style.use("seaborn-v0_8-whitegrid")
    args = build_parser().parse_args()

    full = _load_condition_summary("full", args.full_summary)
    weak = _load_condition_summary("weak", args.weak_summary)
    append = _load_condition_summary("append", args.append_summary)
    _validate_alignment(full, weak, append)

    main_dir = args.output_dir / "main"
    supplementary_dir = args.output_dir / "supplementary"
    main_dir.mkdir(parents=True, exist_ok=True)
    supplementary_dir.mkdir(parents=True, exist_ok=True)

    main_paths = [
        _plot_nodes_full_vs_weak_vs_append(full, weak, append, main_dir),
        _plot_group_reuse_full_vs_weak_vs_append(full, weak, append, main_dir),
        _plot_node_savings_full_vs_weak(full, weak, append, main_dir),
    ]
    main_csv_paths = [
        _write_nodes_full_vs_weak_vs_append_csv(full, weak, append, main_dir),
        _write_group_reuse_full_vs_weak_vs_append_csv(full, weak, append, main_dir),
        _write_node_savings_full_vs_weak_csv(full, weak, append, main_dir),
        _write_experiment_summary_table(full, weak, append, main_dir),
    ]

    supplementary_paths = [
        _plot_new_vs_reused_nodes_full(full, supplementary_dir),
        _plot_structure_and_provenance(full, supplementary_dir),
        _plot_compression_ratio_over_time(full, weak, supplementary_dir),
        _plot_reuse_ratio_over_time(full, weak, append, supplementary_dir),
        _plot_edge_savings_over_time(full, weak, append, supplementary_dir),
        _plot_group_compression_ratio(full, weak, append, supplementary_dir),
        _plot_group_new_edges_and_provenance(full, weak, supplementary_dir),
        _plot_canonical_density_over_time(full, weak, append, supplementary_dir),
        _write_new_vs_reused_nodes_full_csv(full, supplementary_dir),
        _write_structure_and_provenance_csv(full, supplementary_dir),
    ]
    skipped: list[tuple[str, str]] = []

    print("generated_main_figures:")
    for path in main_paths:
        print(path)
    print("generated_main_csv:")
    for path in main_csv_paths:
        print(path)
    print("generated_supplementary_figures:")
    for path in supplementary_paths:
        print(path)
    print("skipped_figures:")
    if skipped:
        for name, reason in skipped:
            print(f"{name}: {reason}")
    else:
        print("none")
    return 0


def _load_condition_summary(name: str, path: Path) -> ConditionSummary:
    """Load one condition summary with fallback support for older layouts."""
    resolved = _resolve_summary_path_with_fallback(path)
    if not resolved.exists():
        raise SystemExit(f"Missing {name} summary file: {path}")

    summary = json.loads(resolved.read_text(encoding="utf-8"))
    records = _build_records(summary, name)
    if not records:
        raise SystemExit(f"Summary contains no document records: {resolved}")
    return ConditionSummary(
        name=name,
        label=CONDITION_LABELS[name],
        path=resolved,
        summary=summary,
        records=records,
    )


def _resolve_summary_path_with_fallback(path: Path) -> Path:
    """Resolve a summary path, preferring flattened outputs with legacy fallbacks."""
    if path.exists():
        return path

    relative = path
    try:
        relative = path.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        pass

    spec = _condition_spec_from_path(relative)
    if spec is None:
        return path

    for candidate in legacy_run_summary_candidates(PROJECT_ROOT / "outputs", backend=spec["backend"], merge_mode=spec["merge_mode"], canonicalization_mode=spec["canonicalization_mode"], prompt_mode=spec["prompt_mode"]):
        if candidate.exists():
            print(f"warning: using legacy summary path {candidate} for missing {path}")
            return candidate
    return path


def _condition_spec_from_path(path: Path) -> dict[str, str] | None:
    """Infer merge/canonicalization settings from a flattened summary path."""
    parts = list(path.parts)
    if len(parts) != 4 or parts[0] != "outputs" or parts[3] != "summary.json":
        return None
    backend = _legacy_backend_for_namespace(parts[1])
    condition = parts[2]
    mapping = {
        "canonical_full": {
            "backend": backend,
            "merge_mode": "canonical",
            "canonicalization_mode": "full",
            "prompt_mode": "full",
        },
        "canonical_weak": {
            "backend": backend,
            "merge_mode": "canonical",
            "canonicalization_mode": "weak",
            "prompt_mode": "full",
        },
        "append_only": {
            "backend": backend,
            "merge_mode": "append_only",
            "canonicalization_mode": "full",
            "prompt_mode": "full",
        },
        "compact_prompt": {
            "backend": backend,
            "merge_mode": "canonical",
            "canonicalization_mode": "full",
            "prompt_mode": "compact",
        },
    }
    return mapping.get(condition)


def _legacy_backend_for_namespace(namespace: str) -> str:
    """Map model-based namespaces to legacy backend namespaces for fallback reads."""
    if namespace.startswith("gpt-"):
        return "gpt"
    if namespace.startswith("qwen"):
        return "qwen"
    return namespace


def _build_records(summary: dict[str, object], name: str) -> list[StepRecord]:
    """Normalize and order per-document records from a run summary."""
    documents = summary.get("documents", [])
    if not isinstance(documents, list):
        return []

    ordered = sorted(
        (document for document in documents if isinstance(document, dict)),
        key=lambda document: (
            int(document.get("repeat_index", 0) or 0),
            str(document.get("document_id", "")),
        ),
    )

    cumulative_units = 0
    records: list[StepRecord] = []
    for step_index, document in enumerate(ordered, start=1):
        repeat_index = int(document.get("repeat_index", 0) or 0)
        document_id = str(document.get("document_id", ""))
        units = int(document.get("units") or 0)
        cumulative_units += units

        if name == "append":
            new_nodes = int(document.get("append_only_new_nodes_added") or 0)
            reused_nodes = int(document.get("append_only_reused_nodes") or 0)
            new_edges = int(document.get("append_only_new_edges_added") or 0)
            total_nodes = int(document.get("append_only_total_nodes") or 0)
            total_edges = int(document.get("append_only_total_edges") or 0)
        else:
            new_nodes = int(document.get("canonical_new_nodes_added") or 0)
            reused_nodes = int(document.get("canonical_reused_nodes") or 0)
            new_edges = int(document.get("canonical_new_edges_added") or 0)
            total_nodes = int(document.get("canonical_total_nodes") or 0)
            total_edges = int(document.get("canonical_total_edges") or 0)

        denominator = new_nodes + reused_nodes
        reuse_ratio = (reused_nodes / denominator) if denominator else 0.0
        compression_ratio = (cumulative_units / total_nodes) if total_nodes else 0.0
        density = (total_edges / total_nodes) if total_nodes else 0.0
        records.append(
            StepRecord(
                step_index=step_index,
                repeat_index=repeat_index,
                document_id=document_id,
                group=_infer_group(document_id),
                units=units,
                new_nodes=new_nodes,
                reused_nodes=reused_nodes,
                new_edges=new_edges,
                provenance_new_records=int(document.get("provenance_new_records") or 0),
                total_nodes=total_nodes,
                total_edges=total_edges,
                reuse_ratio=reuse_ratio,
                compression_ratio=compression_ratio,
                canonical_density=density,
            )
        )
    return records


def _infer_group(document_id: str) -> str:
    """Infer the controlled-corpus group from the document id prefix."""
    prefix = document_id[:1].lower()
    return {
        "a": "group_a_core",
        "b": "group_b_paraphrase",
        "c": "group_c_updates",
        "d": "group_d_boundary",
    }.get(prefix, "unknown")


def _validate_alignment(full: ConditionSummary, weak: ConditionSummary, append: ConditionSummary) -> None:
    """Validate that summaries are compatible for direct comparison plotting."""
    summaries = [full, weak, append]
    for item in summaries:
        _validate_successful_summary(item)

    datasets = {str(item.summary.get("dataset")) for item in summaries}
    if len(datasets) != 1:
        raise SystemExit(f"Summaries do not align on dataset: {sorted(datasets)}")

    document_counts = {int(item.summary.get("document_count") or len(item.records)) for item in summaries}
    if len(document_counts) != 1:
        raise SystemExit(f"Summaries do not align on document_count: {sorted(document_counts)}")

    repeats = {int(item.summary.get("repeat") or 0) for item in summaries}
    if len(repeats) != 1:
        raise SystemExit(f"Summaries do not align on repeat count: {sorted(repeats)}")

    key_sets = {
        item.name: {(record.repeat_index, record.document_id) for record in item.records}
        for item in summaries
    }
    reference = key_sets["full"]
    for name, keys in key_sets.items():
        if keys != reference:
            raise SystemExit(f"Summary alignment failed for {name}: document keys do not match full")

    if str(full.summary.get("merge_mode")) != "canonical":
        raise SystemExit(f"Full summary has merge_mode={full.summary.get('merge_mode')}, expected canonical")
    if str(weak.summary.get("merge_mode")) != "canonical":
        raise SystemExit(f"Weak summary has merge_mode={weak.summary.get('merge_mode')}, expected canonical")
    if str(append.summary.get("merge_mode")) != "append_only":
        raise SystemExit(f"Append summary has merge_mode={append.summary.get('merge_mode')}, expected append_only")

    invalid_append = [record for record in append.records if record.reused_nodes != 0]
    if invalid_append:
        first = invalid_append[0]
        raise SystemExit(
            "Append-only summary is invalid: append_only reused_nodes must be zero, "
            f"found {first.reused_nodes} at (repeat_index={first.repeat_index}, document_id={first.document_id})"
        )


def _validate_successful_summary(condition: ConditionSummary) -> None:
    """Fail clearly when a summary contains failed document records."""
    documents = condition.summary.get("documents")
    if not isinstance(documents, list):
        raise SystemExit(f"{condition.label} summary has no document list: {condition.path}")
    if int(condition.summary.get("document_count") or 0) != len(documents):
        raise SystemExit(
            f"{condition.label} summary document_count does not match documents length: {condition.path}"
        )
    for document in documents:
        if not isinstance(document, dict):
            raise SystemExit(f"{condition.label} summary contains a non-object document record: {condition.path}")
        if document.get("error"):
            raise SystemExit(
                f"{condition.label} summary contains a failed document "
                f"({document.get('repeat_index')}, {document.get('document_id')}): {document.get('error')}"
            )
        if document.get("graph_validation_passed") is not True:
            raise SystemExit(
                f"{condition.label} summary contains an invalid graph record "
                f"({document.get('repeat_index')}, {document.get('document_id')})"
            )


def _plot_nodes_full_vs_weak_vs_append(
    full: ConditionSummary,
    weak: ConditionSummary,
    append: ConditionSummary,
    output_dir: Path,
) -> Path:
    """Plot cumulative node growth for full, weak, and append-only conditions."""
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_condition_series(axis, full.records, full.label, marker=SERIES_MARKERS["full"], linestyle=SERIES_LINESTYLES["full"])
    _plot_condition_series(axis, weak.records, weak.label, marker=SERIES_MARKERS["weak"], linestyle=SERIES_LINESTYLES["weak"])
    _plot_condition_series(axis, append.records, append.label, marker=SERIES_MARKERS["append"], linestyle=SERIES_LINESTYLES["append"])
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Cumulative Nodes", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axis, loc="upper left")
    _style_step_axis(axis, full.records)
    figure.tight_layout()
    output_path = output_dir / "nodes_full_vs_weak_vs_append.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_group_reuse_full_vs_weak_vs_append(
    full: ConditionSummary,
    weak: ConditionSummary,
    append: ConditionSummary,
    output_dir: Path,
) -> Path:
    """Plot grouped mean reuse ratio by dataset group across conditions."""
    aggregates = {
        "full": _group_aggregates(full.records),
        "weak": _group_aggregates(weak.records),
        "append": _group_aggregates(append.records),
    }
    positions = list(range(len(GROUP_ORDER)))
    width = 0.22
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    for offset, condition in enumerate(("full", "weak", "append")):
        axis.bar(
            [position + (offset - 1) * width for position in positions],
            [aggregates[condition][group].mean_reuse_ratio for group in GROUP_ORDER],
            width=width,
            label=CONDITION_LABELS[condition],
            hatch=CONDITION_HATCHES[condition],
            edgecolor="black",
            linewidth=BAR_EDGE_WIDTH,
        )
    axis.set_xlabel("Group", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Mean Reuse Ratio", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylim(0, 1)
    axis.set_xticks(positions)
    axis.set_xticklabels([GROUP_LABELS[group] for group in GROUP_ORDER])
    _place_legend(axis, loc="upper right")
    _style_group_axis(axis)
    figure.tight_layout()
    output_path = output_dir / "group_reuse_full_vs_weak_vs_append.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_new_vs_reused_nodes_full(full: ConditionSummary, output_dir: Path) -> Path:
    """Plot new vs reused nodes over processing steps for full canonicalization."""
    x_values = [record.step_index for record in full.records]
    width = 0.4
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.bar(
        [x - width / 2 for x in x_values],
        [record.new_nodes for record in full.records],
        width=width,
        label="New",
        hatch="//",
        edgecolor="black",
        linewidth=BAR_EDGE_WIDTH,
    )
    axis.bar(
        [x + width / 2 for x in x_values],
        [record.reused_nodes for record in full.records],
        width=width,
        label="Reused",
        hatch="\\\\",
        edgecolor="black",
        linewidth=BAR_EDGE_WIDTH,
    )
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Node Count", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axis, loc="upper right")
    _style_step_axis(axis, full.records)
    figure.tight_layout()
    output_path = output_dir / "new_vs_reused_nodes_full.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_structure_and_provenance(full: ConditionSummary, output_dir: Path) -> Path:
    """Plot structure growth and provenance accumulation for the full canonical condition."""
    x_values = [record.step_index for record in full.records]
    cumulative_provenance = _cumulative_provenance(full.records)
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_line(axis, x_values, [record.total_nodes for record in full.records], label="Nodes", marker="o", linestyle="-")
    _plot_line(axis, x_values, [record.total_edges for record in full.records], label="Edges", marker="s", linestyle="--")
    _plot_line(axis, x_values, cumulative_provenance, label="Provenance", marker="^", linestyle=":")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Cumulative Count", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axis, loc="upper left")
    _style_step_axis(axis, full.records)
    figure.tight_layout()
    output_path = output_dir / "structure_and_provenance.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_node_savings_full_vs_weak(
    full: ConditionSummary,
    weak: ConditionSummary,
    append: ConditionSummary,
    output_dir: Path,
) -> Path:
    """Plot node savings relative to append-only for full and weak canonicalization."""
    x_values = [record.step_index for record in full.records]
    full_savings = [append_record.total_nodes - full_record.total_nodes for full_record, append_record in zip(full.records, append.records, strict=True)]
    weak_savings = [append_record.total_nodes - weak_record.total_nodes for weak_record, append_record in zip(weak.records, append.records, strict=True)]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_line(axis, x_values, full_savings, label="Full Savings", marker="o", linestyle="-")
    _plot_line(axis, x_values, weak_savings, label="Weak Savings", marker="s", linestyle="--")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Node Savings", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axis, loc="upper left")
    _style_step_axis(axis, full.records)
    figure.tight_layout()
    output_path = output_dir / "node_savings_full_vs_weak.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_compression_ratio_over_time(
    full: ConditionSummary,
    weak: ConditionSummary,
    output_dir: Path,
) -> Path:
    """Plot compression ratio over time for full and weak canonicalization."""
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_line(axis, [record.step_index for record in full.records], [record.compression_ratio for record in full.records], label="Full", marker="o", linestyle="-")
    _plot_line(axis, [record.step_index for record in weak.records], [record.compression_ratio for record in weak.records], label="Weak", marker="s", linestyle="--")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Compression Ratio", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axis, loc="upper left")
    _style_step_axis(axis, full.records)
    figure.tight_layout()
    output_path = output_dir / "compression_ratio_over_time.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_reuse_ratio_over_time(
    full: ConditionSummary,
    weak: ConditionSummary,
    append: ConditionSummary,
    output_dir: Path,
) -> Path:
    """Plot reuse ratio over time for all three conditions."""
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_line(axis, [record.step_index for record in full.records], [record.reuse_ratio for record in full.records], label="Full", marker="o", linestyle="-")
    _plot_line(axis, [record.step_index for record in weak.records], [record.reuse_ratio for record in weak.records], label="Weak", marker="s", linestyle="--")
    _plot_line(axis, [record.step_index for record in append.records], [record.reuse_ratio for record in append.records], label="Append-only", marker="^", linestyle=":")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Reuse Ratio", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylim(0, 1)
    _place_legend(axis, loc="upper left")
    _style_step_axis(axis, full.records)
    figure.tight_layout()
    output_path = output_dir / "reuse_ratio_over_time.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_edge_savings_over_time(
    full: ConditionSummary,
    weak: ConditionSummary,
    append: ConditionSummary,
    output_dir: Path,
) -> Path:
    """Plot edge savings relative to append-only for full and weak canonicalization."""
    x_values = [record.step_index for record in full.records]
    full_savings = [append_record.total_edges - full_record.total_edges for full_record, append_record in zip(full.records, append.records, strict=True)]
    weak_savings = [append_record.total_edges - weak_record.total_edges for weak_record, append_record in zip(weak.records, append.records, strict=True)]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_line(axis, x_values, full_savings, label="Full Savings", marker="o", linestyle="-")
    _plot_line(axis, x_values, weak_savings, label="Weak Savings", marker="s", linestyle="--")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Edge Savings", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axis, loc="upper left")
    _style_step_axis(axis, full.records)
    figure.tight_layout()
    output_path = output_dir / "edge_savings_over_time.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_group_compression_ratio(
    full: ConditionSummary,
    weak: ConditionSummary,
    append: ConditionSummary,
    output_dir: Path,
) -> Path:
    """Plot grouped mean compression ratio across conditions."""
    aggregates = {
        "full": _group_aggregates(full.records),
        "weak": _group_aggregates(weak.records),
        "append": _group_aggregates(append.records),
    }
    positions = list(range(len(GROUP_ORDER)))
    width = 0.22
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    for offset, condition in enumerate(("full", "weak", "append")):
        axis.bar(
            [position + (offset - 1) * width for position in positions],
            [aggregates[condition][group].mean_compression_ratio for group in GROUP_ORDER],
            width=width,
            label=CONDITION_LABELS[condition],
            hatch=CONDITION_HATCHES[condition],
            edgecolor="black",
            linewidth=BAR_EDGE_WIDTH,
        )
    axis.set_xlabel("Group", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Mean Compression Ratio", fontsize=AXIS_LABEL_SIZE)
    axis.set_xticks(positions)
    axis.set_xticklabels([GROUP_LABELS[group] for group in GROUP_ORDER])
    _place_legend(axis, loc="upper right")
    _style_group_axis(axis)
    figure.tight_layout()
    output_path = output_dir / "group_compression_ratio.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_group_new_edges_and_provenance(
    full: ConditionSummary,
    weak: ConditionSummary,
    output_dir: Path,
) -> Path:
    """Plot grouped new-edge and provenance behavior for full and weak canonicalization."""
    full_aggregates = _group_aggregates(full.records)
    weak_aggregates = _group_aggregates(weak.records)
    positions = list(range(len(GROUP_ORDER)))
    width = 0.18
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    series = [
        ("Full Edges", full_aggregates, "mean_new_edges", "//"),
        ("Full Prov", full_aggregates, "mean_provenance", ".."),
        ("Weak Edges", weak_aggregates, "mean_new_edges", "\\\\"),
        ("Weak Prov", weak_aggregates, "mean_provenance", "xx"),
    ]
    for offset, (label, aggregates, attr, hatch) in enumerate(series):
        axis.bar(
            [position + (offset - 1.5) * width for position in positions],
            [getattr(aggregates[group], attr) for group in GROUP_ORDER],
            width=width,
            label=label,
            hatch=hatch,
            edgecolor="black",
            linewidth=BAR_EDGE_WIDTH,
        )
    axis.set_xlabel("Group", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Mean Count", fontsize=AXIS_LABEL_SIZE)
    axis.set_xticks(positions)
    axis.set_xticklabels([GROUP_LABELS[group] for group in GROUP_ORDER])
    _place_legend(axis, loc="upper right", ncol=2)
    _style_group_axis(axis)
    figure.tight_layout()
    output_path = output_dir / "group_new_edges_and_provenance.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_canonical_density_over_time(
    full: ConditionSummary,
    weak: ConditionSummary,
    append: ConditionSummary,
    output_dir: Path,
) -> Path:
    """Plot graph density over time across all conditions."""
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_line(axis, [record.step_index for record in full.records], [record.canonical_density for record in full.records], label="Full", marker="o", linestyle="-")
    _plot_line(axis, [record.step_index for record in weak.records], [record.canonical_density for record in weak.records], label="Weak", marker="s", linestyle="--")
    _plot_line(axis, [record.step_index for record in append.records], [record.canonical_density for record in append.records], label="Append-only", marker="^", linestyle=":")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Canonical Density", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axis, loc="upper left")
    _style_step_axis(axis, full.records)
    figure.tight_layout()
    output_path = output_dir / "canonical_density_over_time.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _write_nodes_full_vs_weak_vs_append_csv(
    full: ConditionSummary,
    weak: ConditionSummary,
    append: ConditionSummary,
    output_dir: Path,
) -> Path:
    """Write exact plotted values for cumulative node comparison."""
    output_path = output_dir / "nodes_full_vs_weak_vs_append.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "step_index",
                "repeat_index",
                "document_id",
                "full_total_nodes",
                "weak_total_nodes",
                "append_total_nodes",
            ],
        )
        writer.writeheader()
        for full_record, weak_record, append_record in zip(full.records, weak.records, append.records, strict=True):
            writer.writerow(
                {
                    "step_index": full_record.step_index,
                    "repeat_index": full_record.repeat_index,
                    "document_id": full_record.document_id,
                    "full_total_nodes": full_record.total_nodes,
                    "weak_total_nodes": weak_record.total_nodes,
                    "append_total_nodes": append_record.total_nodes,
                }
            )
    return output_path


def _write_group_reuse_full_vs_weak_vs_append_csv(
    full: ConditionSummary,
    weak: ConditionSummary,
    append: ConditionSummary,
    output_dir: Path,
) -> Path:
    """Write grouped mean reuse ratios across conditions."""
    full_aggregates = _group_aggregates(full.records)
    weak_aggregates = _group_aggregates(weak.records)
    append_aggregates = _group_aggregates(append.records)
    output_path = output_dir / "group_reuse_full_vs_weak_vs_append.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["group", "full_mean_reuse_ratio", "weak_mean_reuse_ratio", "append_mean_reuse_ratio"],
        )
        writer.writeheader()
        for group in GROUP_ORDER:
            writer.writerow(
                {
                    "group": GROUP_LABELS[group],
                    "full_mean_reuse_ratio": full_aggregates[group].mean_reuse_ratio,
                    "weak_mean_reuse_ratio": weak_aggregates[group].mean_reuse_ratio,
                    "append_mean_reuse_ratio": append_aggregates[group].mean_reuse_ratio,
                }
            )
    return output_path


def _write_new_vs_reused_nodes_full_csv(full: ConditionSummary, output_dir: Path) -> Path:
    """Write exact plotted values for new vs reused nodes under full canonicalization."""
    output_path = output_dir / "new_vs_reused_nodes_full.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["step_index", "repeat_index", "document_id", "new_nodes", "reused_nodes"],
        )
        writer.writeheader()
        for record in full.records:
            writer.writerow(
                {
                    "step_index": record.step_index,
                    "repeat_index": record.repeat_index,
                    "document_id": record.document_id,
                    "new_nodes": record.new_nodes,
                    "reused_nodes": record.reused_nodes,
                }
            )
    return output_path


def _write_structure_and_provenance_csv(full: ConditionSummary, output_dir: Path) -> Path:
    """Write exact plotted values for the structure/provenance figure."""
    output_path = output_dir / "structure_and_provenance.csv"
    cumulative_provenance = _cumulative_provenance(full.records)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "step_index",
                "repeat_index",
                "document_id",
                "canonical_total_nodes",
                "canonical_total_edges",
                "cumulative_provenance_records",
            ],
        )
        writer.writeheader()
        for record, provenance in zip(full.records, cumulative_provenance, strict=True):
            writer.writerow(
                {
                    "step_index": record.step_index,
                    "repeat_index": record.repeat_index,
                    "document_id": record.document_id,
                    "canonical_total_nodes": record.total_nodes,
                    "canonical_total_edges": record.total_edges,
                    "cumulative_provenance_records": provenance,
                }
            )
    return output_path


def _write_node_savings_full_vs_weak_csv(
    full: ConditionSummary,
    weak: ConditionSummary,
    append: ConditionSummary,
    output_dir: Path,
) -> Path:
    """Write exact plotted values for node savings relative to append-only."""
    output_path = output_dir / "node_savings_full_vs_weak.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "step_index",
                "repeat_index",
                "document_id",
                "full_node_savings",
                "weak_node_savings",
            ],
        )
        writer.writeheader()
        for full_record, weak_record, append_record in zip(full.records, weak.records, append.records, strict=True):
            writer.writerow(
                {
                    "step_index": full_record.step_index,
                    "repeat_index": full_record.repeat_index,
                    "document_id": full_record.document_id,
                    "full_node_savings": append_record.total_nodes - full_record.total_nodes,
                    "weak_node_savings": append_record.total_nodes - weak_record.total_nodes,
                }
            )
    return output_path


def _write_experiment_summary_table(
    full: ConditionSummary,
    weak: ConditionSummary,
    append: ConditionSummary,
    output_dir: Path,
) -> Path:
    """Write one compact summary table for the three comparison conditions."""
    output_path = output_dir / "experiment_summary_table.csv"
    rows = [
        _summary_row(full, append),
        _summary_row(weak, append),
        _summary_row(append, append),
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "condition",
                "final_total_nodes",
                "final_total_edges",
                "total_reused_nodes",
                "total_new_nodes",
                "mean_reuse_ratio",
                "final_node_savings_vs_append",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return output_path


def _summary_row(condition: ConditionSummary, append: ConditionSummary) -> dict[str, object]:
    """Build one summary row for the experiment summary table."""
    final_record = condition.records[-1]
    append_final = append.records[-1]
    return {
        "condition": condition.label,
        "final_total_nodes": final_record.total_nodes,
        "final_total_edges": final_record.total_edges,
        "total_reused_nodes": sum(record.reused_nodes for record in condition.records),
        "total_new_nodes": sum(record.new_nodes for record in condition.records),
        "mean_reuse_ratio": mean(record.reuse_ratio for record in condition.records),
        "final_node_savings_vs_append": append_final.total_nodes - final_record.total_nodes,
    }


def _group_aggregates(records: list[StepRecord]) -> dict[str, GroupAggregate]:
    """Aggregate records by controlled-corpus group."""
    grouped: dict[str, list[StepRecord]] = {group: [] for group in GROUP_ORDER}
    for record in records:
        if record.group in grouped:
            grouped[record.group].append(record)

    aggregates: dict[str, GroupAggregate] = {}
    for group in GROUP_ORDER:
        values = grouped[group]
        if not values:
            aggregates[group] = GroupAggregate(0.0, 0.0, 0.0, 0.0)
            continue
        aggregates[group] = GroupAggregate(
            mean_reuse_ratio=mean(record.reuse_ratio for record in values),
            mean_compression_ratio=mean(record.compression_ratio for record in values),
            mean_new_edges=mean(record.new_edges for record in values),
            mean_provenance=mean(record.provenance_new_records for record in values),
        )
    return aggregates


def _plot_condition_series(axis: plt.Axes, records: list[StepRecord], label: str, *, marker: str, linestyle: str) -> None:
    """Plot one condition's cumulative node trajectory."""
    _plot_line(
        axis,
        [record.step_index for record in records],
        [record.total_nodes for record in records],
        label=label,
        marker=marker,
        linestyle=linestyle,
    )


def _plot_line(axis: plt.Axes, x_values: list[int], y_values: list[float | int], *, label: str | None = None, marker: str = "o", linestyle: str = "-") -> None:
    """Draw one consistently styled line series."""
    axis.plot(
        x_values,
        y_values,
        label=label,
        marker=marker,
        linestyle=linestyle,
        linewidth=LINE_WIDTH,
        markersize=4,
        markevery=MARK_EVERY,
    )


def _cumulative_provenance(records: list[StepRecord]) -> list[int]:
    """Return cumulative provenance counts over ordered records."""
    total = 0
    values: list[int] = []
    for record in records:
        total += record.provenance_new_records
        values.append(total)
    return values


def _style_step_axis(axis: plt.Axes, records: list[StepRecord]) -> None:
    """Apply consistent styling to stepwise plots."""
    axis.grid(True, linestyle="--", linewidth=0.5, alpha=GRID_ALPHA)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    axis.set_axisbelow(True)
    axis.set_xticks(_sparse_step_ticks(len(records)))
    boundary = _repeat_boundary(records)
    if boundary is not None:
        axis.axvline(boundary, color=REPEAT_BOUNDARY_COLOR, linestyle="--", linewidth=REPEAT_BOUNDARY_WIDTH)


def _style_group_axis(axis: plt.Axes) -> None:
    """Apply consistent styling to grouped bar plots."""
    axis.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=GRID_ALPHA)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    axis.set_axisbelow(True)


def _sparse_step_ticks(count: int) -> list[int]:
    """Return sparse step ticks, always including the final step."""
    if count <= 0:
        return []
    ticks = list(range(1, count + 1, 5))
    if ticks[-1] != count:
        ticks.append(count)
    return ticks


def _repeat_boundary(records: list[StepRecord]) -> float | None:
    """Return the x-coordinate of the repeat boundary, if present."""
    for index in range(1, len(records)):
        if records[index - 1].repeat_index != records[index].repeat_index:
            return records[index].step_index - 0.5
    return None


def _place_legend(axis: plt.Axes, *, loc: str = "best", ncol: int = 1) -> None:
    """Place a compact legend that stays readable in paper figures."""
    axis.legend(loc=loc, fontsize=LEGEND_SIZE, frameon=False, ncol=ncol)


if __name__ == "__main__":
    raise SystemExit(main())
