"""python3 scripts/plot_diagnostics.py --summary outputs/qwen-max/canonical_full/summary.json --append-summary outputs/qwen-max/append_only/summary.json"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.output_paths import legacy_run_summary_candidates, resolve_run_output_dir

DEFAULT_SUMMARY_PATH = resolve_run_output_dir(
    PROJECT_ROOT / "outputs",
    model_id="qwen-max",
    merge_mode="canonical",
    canonicalization_mode="full",
    prompt_mode="full",
) / "summary.json"
DEFAULT_APPEND_SUMMARY_PATH = resolve_run_output_dir(
    PROJECT_ROOT / "outputs",
    model_id="qwen-max",
    merge_mode="append_only",
    canonicalization_mode="full",
    prompt_mode="full",
) / "summary.json"
FIGURE_SIZE = (5, 4)
TWO_PANEL_FIGURE_SIZE = (5, 6.5)
AXIS_LABEL_SIZE = 11
TICK_LABEL_SIZE = 9
LEGEND_SIZE = 8
LINE_WIDTH = 1.5
MARK_EVERY = 5
BORDER_LINE_WIDTH = 0.8
GRID_ALPHA = 0.22
REPEAT_BOUNDARY_COLOR = "0.78"
REPEAT_BOUNDARY_WIDTH = 0.6
SAVINGS_FILL_ALPHA = 0.08
BAR_HATCHES = {
    "Canonical New Nodes": "//",
    "Canonical Reused Nodes": "\\\\",
}
REPEAT_HATCHES = {
    1: "//",
    2: "\\\\",
}
GROUP_COMPARISON_HATCHES = {
    "P1 New": "//",
    "P1 Reused": "..",
    "P2 New": "\\\\",
    "P2 Reused": "xx",
    "P1 Edges": "//",
    "P1 Prov": "--",
    "P2 Edges": "\\\\",
    "P2 Prov": "oo",
    "P1 Canonical": "//",
    "P1 Baseline": "..",
    "P2 Canonical": "\\\\",
    "P2 Baseline": "xx",
}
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


@dataclass(slots=True)
class StepMetrics:
    """Metrics for one ordered document-processing step."""

    step_index: int
    repeat_index: int
    document_id: str
    group: str
    phase_label: str
    units: int
    nodes: int
    edges: int
    canonical_new_nodes_added: int
    canonical_reused_nodes: int
    canonical_new_edges_added: int
    provenance_new_records: int
    canonical_total_nodes: int
    canonical_total_edges: int
    reuse_ratio: float
    cumulative_units: int
    compression_ratio: float
    canonical_density: float


@dataclass(slots=True)
class GroupMetrics:
    """Aggregated metrics for one group and repeat combination."""

    group: str
    repeat_index: int
    phase_label: str
    mean_units: float
    mean_canonical_new_nodes_added: float
    mean_canonical_reused_nodes: float
    mean_canonical_new_edges_added: float
    mean_provenance_new_records: float
    mean_reuse_ratio: float
    mean_compression_ratio: float
    mean_canonical_density: float
    std_canonical_new_nodes_added: float
    std_canonical_reused_nodes: float
    std_reuse_ratio: float
    std_compression_ratio: float


@dataclass(slots=True)
class AppendOnlyValidationResult:
    """Validation result for optional append-only comparison inputs."""

    is_valid: bool
    reason: str | None
    summary: dict[str, object] | None


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for diagnostic plotting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--append-summary", type=Path, default=DEFAULT_APPEND_SUMMARY_PATH)
    return parser


def main() -> int:
    """Generate publication-quality diagnostic figures from a run summary."""
    plt.style.use("seaborn-v0_8-whitegrid")
    args = build_parser().parse_args()
    summary = _load_summary(args.summary)
    metrics = _build_step_metrics(summary)
    if not metrics:
        raise SystemExit(f"No document records found in {args.summary}")
    group_metrics = compute_group_metrics(metrics)
    append_validation = _validate_append_only_summary(args.append_summary, summary, metrics)

    resolved_summary_path = _resolve_summary_path_with_fallback(args.summary)
    figures_dir = _resolve_figures_dir(resolved_summary_path)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Main-paper figures: directly support the core paper narrative.
    main_paper_paths = [
        _plot_canonical_new_vs_reused_nodes(metrics, figures_dir),
        _plot_canonical_growth_and_provenance(metrics, figures_dir),
    ]
    main_paper_csv_paths = [
        _write_canonical_new_vs_reused_nodes_csv(metrics, figures_dir),
        _write_canonical_growth_and_provenance_csv(metrics, figures_dir),
    ]
    # Supplementary figures: keep detailed diagnostics and supporting tables available.
    supplementary_paths = [
        _plot_canonical_graph_growth(metrics, figures_dir),
        _plot_provenance_vs_structure(metrics, figures_dir),
        _plot_reuse_ratio_over_time(metrics, figures_dir),
        _plot_compression_ratio_over_time(metrics, figures_dir),
        _plot_canonical_density_over_time(metrics, figures_dir),
        _write_metrics_table(metrics, figures_dir),
        _write_group_metrics_table(group_metrics, figures_dir),
        _plot_group_reuse_ratio(group_metrics, figures_dir),
        _plot_group_new_vs_reused_nodes(group_metrics, figures_dir),
        _plot_group_compression_ratio(group_metrics, figures_dir),
        _plot_group_new_edges_and_provenance(group_metrics, figures_dir),
    ]
    skipped_paths = [
        str(figures_dir / "canonical_vs_append_only_nodes.pdf"),
        str(figures_dir / "canonical_vs_append_only_edges.pdf"),
        str(figures_dir / "node_savings_over_time.pdf"),
        str(figures_dir / "edge_savings_over_time.pdf"),
        str(figures_dir / "group_reuse_ratio_vs_baseline.pdf"),
    ]
    skip_reason = "append-only summary not provided"

    if append_validation.is_valid and append_validation.summary is not None:
        baseline_rows = compute_append_only_baseline(metrics, append_validation.summary)
        # Main-paper baseline comparisons: true append-only baseline only.
        main_paper_paths.extend(
            [
                _plot_group_reuse_ratio_vs_baseline(group_metrics, baseline_rows, figures_dir),
                _plot_canonical_vs_append_only_nodes(baseline_rows, metrics, figures_dir),
                _plot_node_savings_over_time(baseline_rows, metrics, figures_dir),
            ]
        )
        main_paper_csv_paths.extend(
            [
                _write_canonical_vs_append_only_nodes_csv(baseline_rows, figures_dir),
                _write_node_savings_over_time_csv(baseline_rows, figures_dir),
                _write_group_reuse_ratio_vs_baseline_csv(group_metrics, baseline_rows, figures_dir),
            ]
        )
        # Supplementary baseline comparisons: useful detail but not central to the main narrative.
        supplementary_paths.extend(
            [
                _write_baseline_comparison_table(baseline_rows, figures_dir),
                _plot_canonical_vs_append_only_edges(baseline_rows, metrics, figures_dir),
                _plot_edge_savings_over_time(baseline_rows, metrics, figures_dir),
            ]
        )
        skipped_paths = []
        skip_reason = ""
    else:
        if append_validation.reason is not None:
            skip_reason = append_validation.reason

    print("MAIN PAPER:")
    for path in main_paper_paths:
        print(path)
    print("SUPPLEMENTARY:")
    for path in supplementary_paths:
        print(path)
    print("skipped_files:")
    for path in skipped_paths:
        print(path)
    if skipped_paths:
        print(f"skip_reason: {skip_reason}")
    print("created_csv_files:")
    for path in main_paper_csv_paths:
        print(path)
    return 0


def _load_summary(path: Path) -> dict[str, object]:
    """Load the experiment summary JSON."""
    resolved_path = _resolve_summary_path_with_fallback(path)
    if not resolved_path.exists():
        raise SystemExit(f"Missing summary file: {path}")
    return json.loads(resolved_path.read_text(encoding="utf-8"))


def _load_optional_summary(path: Path) -> dict[str, object] | None:
    """Load an optional summary file if it exists."""
    resolved_path = _resolve_summary_path_with_fallback(path)
    if not resolved_path.exists():
        return None
    return json.loads(resolved_path.read_text(encoding="utf-8"))


def _resolve_summary_path_with_fallback(path: Path) -> Path:
    """Resolve a summary path, falling back to known legacy locations with a warning."""
    if path.exists():
        return path
    relative = path
    try:
        relative = path.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        pass
    output_root = PROJECT_ROOT / "outputs"
    fallback_specs = {
        Path("outputs/qwen-max/canonical_full/summary.json"): {
            "backend": "qwen",
            "merge_mode": "canonical",
            "canonicalization_mode": "full",
            "prompt_mode": "full",
        },
        Path("outputs/qwen-max/append_only/summary.json"): {
            "backend": "qwen",
            "merge_mode": "append_only",
            "canonicalization_mode": "full",
            "prompt_mode": "full",
        },
    }
    spec = fallback_specs.get(relative)
    if spec is None:
        return path
    for candidate in legacy_run_summary_candidates(output_root, **spec):
        if candidate.exists():
            print(f"warning: using legacy summary path {candidate} for missing {path}")
            return candidate
    return path


def _resolve_figures_dir(summary_path: Path) -> Path:
    """Resolve the shared figures directory under the active output root."""
    resolved = summary_path.resolve()
    parents = resolved.parents
    if len(parents) >= 4 and parents[1].name == "runs":
        return parents[3] / "figures"
    if len(parents) >= 2 and parents[1].name == "outputs":
        return parents[1] / "figures"
    if len(parents) >= 3:
        return parents[2] / "figures"
    if len(parents) >= 2:
        return parents[1] / "figures"
    return summary_path.parent / "figures"


def _build_step_metrics(summary: dict[str, object]) -> list[StepMetrics]:
    """Extract and derive ordered step metrics from the summary payload."""
    documents = summary.get("documents", [])
    if not isinstance(documents, list):
        return []

    ordered_documents = sorted(
        (document for document in documents if isinstance(document, dict)),
        key=lambda document: (
            int(document.get("repeat_index", 0) or 0),
            str(document.get("document_id", "")),
        ),
    )

    cumulative_units = 0
    metrics: list[StepMetrics] = []
    for index, document in enumerate(ordered_documents, start=1):
        units = int(document.get("units") or 0)
        new_nodes = int(document.get("canonical_new_nodes_added") or 0)
        reused_nodes = int(document.get("canonical_reused_nodes") or 0)
        new_edges = int(document.get("canonical_new_edges_added") or 0)
        new_provenance = int(document.get("provenance_new_records") or 0)
        total_nodes = int(document.get("canonical_total_nodes") or 0)
        total_edges = int(document.get("canonical_total_edges") or 0)
        node_count = int(document.get("nodes") or 0)
        edge_count = int(document.get("edges") or 0)
        denominator = new_nodes + reused_nodes
        reuse_ratio = (reused_nodes / denominator) if denominator else 0.0
        cumulative_units += units
        compression_ratio = (cumulative_units / total_nodes) if total_nodes else 0.0
        canonical_density = (total_edges / total_nodes) if total_nodes else 0.0
        metrics.append(
            StepMetrics(
                step_index=index,
                repeat_index=int(document.get("repeat_index", 0) or 0),
                document_id=str(document.get("document_id", "")),
                group=infer_group(str(document.get("document_id", ""))),
                phase_label="construction" if int(document.get("repeat_index", 0) or 0) == 1 else "reuse",
                units=units,
                nodes=node_count,
                edges=edge_count,
                canonical_new_nodes_added=new_nodes,
                canonical_reused_nodes=reused_nodes,
                canonical_new_edges_added=new_edges,
                provenance_new_records=new_provenance,
                canonical_total_nodes=total_nodes,
                canonical_total_edges=total_edges,
                reuse_ratio=reuse_ratio,
                cumulative_units=cumulative_units,
                compression_ratio=compression_ratio,
                canonical_density=canonical_density,
            )
        )
    return metrics


def infer_group(document_id: str) -> str:
    """Infer the controlled-corpus group from the document id prefix."""
    prefix = document_id[:1].lower()
    mapping = {
        "a": "group_a_core",
        "b": "group_b_paraphrase",
        "c": "group_c_updates",
        "d": "group_d_boundary",
    }
    return mapping.get(prefix, "unknown")


def compute_group_metrics(metrics: list[StepMetrics]) -> list[GroupMetrics]:
    """Aggregate step metrics by group and repeat."""
    grouped: dict[tuple[str, int], list[StepMetrics]] = {}
    for metric in metrics:
        grouped.setdefault((metric.group, metric.repeat_index), []).append(metric)

    rows: list[GroupMetrics] = []
    for group in GROUP_ORDER:
        for repeat_index in (1, 2):
            values = grouped.get((group, repeat_index), [])
            if not values:
                continue
            rows.append(
                GroupMetrics(
                    group=group,
                    repeat_index=repeat_index,
                    phase_label="construction" if repeat_index == 1 else "reuse",
                    mean_units=mean(metric.units for metric in values),
                    mean_canonical_new_nodes_added=mean(metric.canonical_new_nodes_added for metric in values),
                    mean_canonical_reused_nodes=mean(metric.canonical_reused_nodes for metric in values),
                    mean_canonical_new_edges_added=mean(metric.canonical_new_edges_added for metric in values),
                    mean_provenance_new_records=mean(metric.provenance_new_records for metric in values),
                    mean_reuse_ratio=mean(metric.reuse_ratio for metric in values),
                    mean_compression_ratio=mean(metric.compression_ratio for metric in values),
                    mean_canonical_density=mean(metric.canonical_density for metric in values),
                    std_canonical_new_nodes_added=_safe_std(metric.canonical_new_nodes_added for metric in values),
                    std_canonical_reused_nodes=_safe_std(metric.canonical_reused_nodes for metric in values),
                    std_reuse_ratio=_safe_std(metric.reuse_ratio for metric in values),
                    std_compression_ratio=_safe_std(metric.compression_ratio for metric in values),
                )
            )
    return rows


def compute_append_only_baseline(
    metrics: list[StepMetrics],
    append_summary: dict[str, object],
    ) -> list[dict[str, float | int | str]]:
    """Align canonical and true append-only summaries by repeat and document id."""
    append_documents = append_summary.get("documents", [])
    if not isinstance(append_documents, list):
        raise SystemExit("Append-only summary has no valid document list.")

    append_index: dict[tuple[int, str], dict[str, object]] = {}
    for document in append_documents:
        if not isinstance(document, dict):
            continue
        key = (
            int(document.get("repeat_index", 0) or 0),
            str(document.get("document_id", "")),
        )
        append_index[key] = document

    rows: list[dict[str, float | int | str]] = []
    for metric in metrics:
        key = (metric.repeat_index, metric.document_id)
        append_document = append_index.get(key)
        if append_document is None:
            raise SystemExit(
                "Append-only summary is missing step "
                f"(repeat_index={metric.repeat_index}, document_id={metric.document_id})."
            )
        append_total_nodes = int(append_document.get("append_only_total_nodes") or 0)
        append_total_edges = int(append_document.get("append_only_total_edges") or 0)
        append_reused_nodes = int(append_document.get("append_only_reused_nodes") or 0)
        if append_reused_nodes != 0:
            raise SystemExit(
                "Append-only summary contains reused nodes, which violates the baseline definition "
                f"for (repeat_index={metric.repeat_index}, document_id={metric.document_id})."
            )
        rows.append(
            {
                "step_index": metric.step_index,
                "repeat_index": metric.repeat_index,
                "document_id": metric.document_id,
                "group": metric.group,
                "canonical_total_nodes": metric.canonical_total_nodes,
                "canonical_total_edges": metric.canonical_total_edges,
                "append_only_total_nodes": append_total_nodes,
                "append_only_total_edges": append_total_edges,
                "append_only_reused_nodes": append_reused_nodes,
                "node_savings": append_total_nodes - metric.canonical_total_nodes,
                "edge_savings": append_total_edges - metric.canonical_total_edges,
            }
        )
    return rows


def _validate_append_only_summary(
    append_summary_path: Path,
    canonical_summary: dict[str, object],
    canonical_metrics: list[StepMetrics],
) -> AppendOnlyValidationResult:
    """Validate the optional append-only summary for true-baseline comparisons."""
    append_summary = _load_optional_summary(append_summary_path)
    if append_summary is None:
        return AppendOnlyValidationResult(
            is_valid=False,
            reason=f"append-only summary not found: {append_summary_path}",
            summary=None,
        )

    append_documents = append_summary.get("documents", [])
    if not isinstance(append_documents, list):
        return AppendOnlyValidationResult(
            is_valid=False,
            reason="append-only summary has no valid document list",
            summary=None,
        )

    canonical_document_count = int(canonical_summary.get("document_count") or len(canonical_metrics))
    append_document_count = int(append_summary.get("document_count") or len(append_documents))
    if canonical_document_count != append_document_count:
        return AppendOnlyValidationResult(
            is_valid=False,
            reason=(
                "append-only summary document_count does not match canonical summary "
                f"({append_document_count} != {canonical_document_count})"
            ),
            summary=None,
        )

    canonical_keys = {(metric.repeat_index, metric.document_id) for metric in canonical_metrics}
    append_keys: set[tuple[int, str]] = set()
    nonzero_total_seen = False

    for document in append_documents:
        if not isinstance(document, dict):
            return AppendOnlyValidationResult(
                is_valid=False,
                reason="append-only summary contains a non-object document record",
                summary=None,
            )
        repeat_index = int(document.get("repeat_index", 0) or 0)
        document_id = str(document.get("document_id", ""))
        key = (repeat_index, document_id)
        append_keys.add(key)

        if str(document.get("merge_mode", "")) != "append_only":
            return AppendOnlyValidationResult(
                is_valid=False,
                reason=(
                    "append-only summary contains a record without merge_mode=append_only "
                    f"at (repeat_index={repeat_index}, document_id={document_id})"
                ),
                summary=None,
            )

        append_reused_nodes = int(document.get("append_only_reused_nodes") or 0)
        if append_reused_nodes != 0:
            return AppendOnlyValidationResult(
                is_valid=False,
                reason=(
                    "append-only summary contains reused nodes "
                    f"at (repeat_index={repeat_index}, document_id={document_id})"
                ),
                summary=None,
            )

        append_total_nodes = int(document.get("append_only_total_nodes") or 0)
        append_total_edges = int(document.get("append_only_total_edges") or 0)
        if append_total_nodes > 0 or append_total_edges > 0:
            nonzero_total_seen = True

    if append_keys != canonical_keys:
        missing = sorted(canonical_keys - append_keys)
        extra = sorted(append_keys - canonical_keys)
        details: list[str] = []
        if missing:
            details.append(f"missing keys: {missing[:3]}")
        if extra:
            details.append(f"extra keys: {extra[:3]}")
        return AppendOnlyValidationResult(
            is_valid=False,
            reason="append-only summary keys do not align with canonical summary; " + "; ".join(details),
            summary=None,
        )

    if canonical_document_count > 0 and not nonzero_total_seen:
        return AppendOnlyValidationResult(
            is_valid=False,
            reason="append-only summary totals are all zero despite a non-empty dataset",
            summary=None,
        )

    return AppendOnlyValidationResult(
        is_valid=True,
        reason=None,
        summary=append_summary,
    )


def _plot_canonical_new_vs_reused_nodes(metrics: list[StepMetrics], figures_dir: Path) -> Path:
    """Plot grouped canonical new-vs-reused node counts over processing steps."""
    x_values = [metric.step_index for metric in metrics]
    width = 0.4
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.bar(
        [x_value - width / 2 for x_value in x_values],
        [metric.canonical_new_nodes_added for metric in metrics],
        width=width,
        label="New",
        hatch=BAR_HATCHES["Canonical New Nodes"],
        edgecolor="black",
        linewidth=0.8,
    )
    axis.bar(
        [x_value + width / 2 for x_value in x_values],
        [metric.canonical_reused_nodes for metric in metrics],
        width=width,
        label="Reused",
        hatch=BAR_HATCHES["Canonical Reused Nodes"],
        edgecolor="black",
        linewidth=0.8,
    )
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Node Count", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axis, loc="upper right")
    _style_axis(axis, metrics)
    figure.tight_layout()
    output_path = figures_dir / "canonical_new_vs_reused_nodes.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_canonical_growth_and_provenance(metrics: list[StepMetrics], figures_dir: Path) -> Path:
    """Create the combined two-panel publication figure for growth and provenance."""
    x_values = [metric.step_index for metric in metrics]
    cumulative_provenance = _cumulative_provenance_records(metrics)

    figure, axes = plt.subplots(
        2,
        1,
        figsize=TWO_PANEL_FIGURE_SIZE,
        sharex=True,
    )

    _plot_series(axes[0], x_values, [metric.canonical_total_nodes for metric in metrics], marker="o", label="Nodes")
    _plot_series(axes[0], x_values, [metric.canonical_total_edges for metric in metrics], marker="s", label="Edges", linestyle="--")
    axes[0].set_ylabel("Cumulative Count", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axes[0], loc="upper left")
    _style_axis(axes[0], metrics)

    _plot_series(axes[1], x_values, cumulative_provenance, marker="^", label="Provenance")
    _plot_series(axes[1], x_values, [metric.canonical_total_edges for metric in metrics], marker="s", label="Edges", linestyle="--")
    axes[1].set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axes[1].set_ylabel("Cumulative Count", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axes[1], loc="upper left")
    _style_axis(axes[1], metrics)

    figure.tight_layout()
    output_path = figures_dir / "canonical_growth_and_provenance.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_canonical_graph_growth(metrics: list[StepMetrics], figures_dir: Path) -> Path:
    """Plot cumulative canonical node and edge growth over processing steps."""
    x_values = [metric.step_index for metric in metrics]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_series(axis, x_values, [metric.canonical_total_nodes for metric in metrics], marker="o", label="Canonical Nodes")
    _plot_series(axis, x_values, [metric.canonical_total_edges for metric in metrics], marker="s", label="Canonical Edges", linestyle="--")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Cumulative Count", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axis)
    _style_axis(axis, metrics)
    figure.tight_layout()
    output_path = figures_dir / "canonical_graph_growth.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_provenance_vs_structure(metrics: list[StepMetrics], figures_dir: Path) -> Path:
    """Plot cumulative provenance growth against cumulative canonical edges."""
    x_values = [metric.step_index for metric in metrics]
    cumulative_provenance = _cumulative_provenance_records(metrics)

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_series(axis, x_values, cumulative_provenance, marker="^", label="Cumulative Provenance")
    _plot_series(axis, x_values, [metric.canonical_total_edges for metric in metrics], marker="s", label="Canonical Edges", linestyle="--")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Cumulative Count", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axis)
    _style_axis(axis, metrics)
    figure.tight_layout()
    output_path = figures_dir / "provenance_vs_structure.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_reuse_ratio_over_time(metrics: list[StepMetrics], figures_dir: Path) -> Path:
    """Plot canonical reuse ratio over processing steps."""
    x_values = [metric.step_index for metric in metrics]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_series(axis, x_values, [metric.reuse_ratio for metric in metrics], marker="o")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Reuse Ratio", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylim(0, 1)
    _style_axis(axis, metrics)
    figure.tight_layout()
    output_path = figures_dir / "reuse_ratio_over_time.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_compression_ratio_over_time(metrics: list[StepMetrics], figures_dir: Path) -> Path:
    """Plot semantic compression ratio over processing steps."""
    x_values = [metric.step_index for metric in metrics]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_series(axis, x_values, [metric.compression_ratio for metric in metrics], marker="D")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Compression Ratio", fontsize=AXIS_LABEL_SIZE)
    _style_axis(axis, metrics)
    figure.tight_layout()
    output_path = figures_dir / "compression_ratio_over_time.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_canonical_density_over_time(metrics: list[StepMetrics], figures_dir: Path) -> Path:
    """Plot canonical semantic density over processing steps."""
    x_values = [metric.step_index for metric in metrics]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    density_values = [metric.canonical_density for metric in metrics]
    _plot_series(axis, x_values, density_values, marker="v")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Canonical Density", fontsize=AXIS_LABEL_SIZE)
    if density_values:
        ymin = min(density_values)
        ymax = max(density_values)
        if ymax > ymin:
            padding = (ymax - ymin) * 0.08
            axis.set_ylim(max(0, ymin - padding), ymax + padding)
    _style_axis(axis, metrics)
    figure.tight_layout()
    output_path = figures_dir / "canonical_density_over_time.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _write_metrics_table(metrics: list[StepMetrics], figures_dir: Path) -> Path:
    """Write the per-step plotting metrics to CSV for downstream analysis."""
    output_path = figures_dir / "plot_metrics_table.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "step_index",
                "repeat_index",
                "document_id",
                "units",
                "canonical_new_nodes_added",
                "canonical_reused_nodes",
                "canonical_new_edges_added",
                "provenance_new_records",
                "canonical_total_nodes",
                "canonical_total_edges",
                "reuse_ratio",
                "compression_ratio",
                "canonical_density",
            ],
        )
        writer.writeheader()
        for metric in metrics:
            writer.writerow(
                {
                    "step_index": metric.step_index,
                    "repeat_index": metric.repeat_index,
                    "document_id": metric.document_id,
                    "units": metric.units,
                    "canonical_new_nodes_added": metric.canonical_new_nodes_added,
                    "canonical_reused_nodes": metric.canonical_reused_nodes,
                    "canonical_new_edges_added": metric.canonical_new_edges_added,
                    "provenance_new_records": metric.provenance_new_records,
                    "canonical_total_nodes": metric.canonical_total_nodes,
                    "canonical_total_edges": metric.canonical_total_edges,
                    "reuse_ratio": metric.reuse_ratio,
                    "compression_ratio": metric.compression_ratio,
                    "canonical_density": metric.canonical_density,
                }
            )
    return output_path


def _write_canonical_new_vs_reused_nodes_csv(metrics: list[StepMetrics], figures_dir: Path) -> Path:
    """Write exact plotted values for the canonical new-vs-reused nodes figure."""
    output_path = figures_dir / "canonical_new_vs_reused_nodes.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "step_index",
                "repeat_index",
                "document_id",
                "canonical_new_nodes_added",
                "canonical_reused_nodes",
            ],
        )
        writer.writeheader()
        for metric in metrics:
            writer.writerow(
                {
                    "step_index": metric.step_index,
                    "repeat_index": metric.repeat_index,
                    "document_id": metric.document_id,
                    "canonical_new_nodes_added": metric.canonical_new_nodes_added,
                    "canonical_reused_nodes": metric.canonical_reused_nodes,
                }
            )
    return output_path


def _write_canonical_growth_and_provenance_csv(metrics: list[StepMetrics], figures_dir: Path) -> Path:
    """Write exact plotted values for the combined growth and provenance figure."""
    output_path = figures_dir / "canonical_growth_and_provenance.csv"
    cumulative_provenance = _cumulative_provenance_records(metrics)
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
        for metric, cumulative_value in zip(metrics, cumulative_provenance, strict=True):
            writer.writerow(
                {
                    "step_index": metric.step_index,
                    "repeat_index": metric.repeat_index,
                    "document_id": metric.document_id,
                    "canonical_total_nodes": metric.canonical_total_nodes,
                    "canonical_total_edges": metric.canonical_total_edges,
                    "cumulative_provenance_records": cumulative_value,
                }
            )
    return output_path


def _write_group_metrics_table(group_metrics: list[GroupMetrics], figures_dir: Path) -> Path:
    """Write aggregated group-level metrics to CSV."""
    output_path = figures_dir / "group_metrics_table.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "group",
                "repeat_index",
                "phase_label",
                "mean_units",
                "mean_canonical_new_nodes_added",
                "mean_canonical_reused_nodes",
                "mean_canonical_new_edges_added",
                "mean_provenance_new_records",
                "mean_reuse_ratio",
                "mean_compression_ratio",
                "mean_canonical_density",
                "std_canonical_new_nodes_added",
                "std_canonical_reused_nodes",
                "std_reuse_ratio",
                "std_compression_ratio",
            ],
        )
        writer.writeheader()
        for row in group_metrics:
            writer.writerow(
                {
                    "group": row.group,
                    "repeat_index": row.repeat_index,
                    "phase_label": row.phase_label,
                    "mean_units": row.mean_units,
                    "mean_canonical_new_nodes_added": row.mean_canonical_new_nodes_added,
                    "mean_canonical_reused_nodes": row.mean_canonical_reused_nodes,
                    "mean_canonical_new_edges_added": row.mean_canonical_new_edges_added,
                    "mean_provenance_new_records": row.mean_provenance_new_records,
                    "mean_reuse_ratio": row.mean_reuse_ratio,
                    "mean_compression_ratio": row.mean_compression_ratio,
                    "mean_canonical_density": row.mean_canonical_density,
                    "std_canonical_new_nodes_added": row.std_canonical_new_nodes_added,
                    "std_canonical_reused_nodes": row.std_canonical_reused_nodes,
                    "std_reuse_ratio": row.std_reuse_ratio,
                    "std_compression_ratio": row.std_compression_ratio,
                }
            )
    return output_path


def _write_baseline_comparison_table(
    baseline_rows: list[dict[str, float | int | str]],
    figures_dir: Path,
) -> Path:
    """Write the append-only baseline comparison table to CSV."""
    output_path = figures_dir / "baseline_comparison_table.csv"
    fieldnames = [
        "step_index",
        "repeat_index",
        "document_id",
        "canonical_total_nodes",
        "canonical_total_edges",
        "append_only_total_nodes",
        "append_only_total_edges",
        "node_savings",
        "edge_savings",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        for row in baseline_rows:
            writer.writerow({field: row[field] for field in fieldnames})
    return output_path


def _write_canonical_vs_append_only_nodes_csv(
    baseline_rows: list[dict[str, float | int | str]],
    figures_dir: Path,
) -> Path:
    """Write exact plotted values for canonical vs append-only node totals."""
    output_path = figures_dir / "canonical_vs_append_only_nodes.csv"
    fieldnames = [
        "step_index",
        "repeat_index",
        "document_id",
        "canonical_total_nodes",
        "append_only_total_nodes",
        "node_savings",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in baseline_rows:
            writer.writerow({field: row[field] for field in fieldnames})
    return output_path


def _write_node_savings_over_time_csv(
    baseline_rows: list[dict[str, float | int | str]],
    figures_dir: Path,
) -> Path:
    """Write exact plotted values for node savings over time."""
    output_path = figures_dir / "node_savings_over_time.csv"
    fieldnames = [
        "step_index",
        "repeat_index",
        "document_id",
        "node_savings",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in baseline_rows:
            writer.writerow({field: row[field] for field in fieldnames})
    return output_path


def _write_group_reuse_ratio_vs_baseline_csv(
    group_metrics: list[GroupMetrics],
    baseline_rows: list[dict[str, float | int | str]],
    figures_dir: Path,
) -> Path:
    """Write exact plotted grouped reuse-ratio values for canonical vs baseline."""
    output_path = figures_dir / "group_reuse_ratio_vs_baseline.csv"
    baseline_group_stats = _baseline_group_reuse_stats(baseline_rows)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "group",
                "repeat_index",
                "canonical_mean_reuse_ratio",
                "append_only_mean_reuse_ratio",
                "canonical_std_reuse_ratio",
                "append_only_std_reuse_ratio",
            ],
        )
        writer.writeheader()
        for group in GROUP_ORDER:
            for repeat_index in (1, 2):
                append_mean, append_std = baseline_group_stats.get((group, repeat_index), (0.0, 0.0))
                writer.writerow(
                    {
                        "group": group,
                        "repeat_index": repeat_index,
                        "canonical_mean_reuse_ratio": _group_metric_value(
                            group_metrics, group, repeat_index, "mean_reuse_ratio"
                        ),
                        "append_only_mean_reuse_ratio": append_mean,
                        "canonical_std_reuse_ratio": _group_metric_value(
                            group_metrics, group, repeat_index, "std_reuse_ratio"
                        ),
                        "append_only_std_reuse_ratio": append_std,
                    }
                )
    return output_path


def _plot_group_reuse_ratio(group_metrics: list[GroupMetrics], figures_dir: Path) -> Path:
    """Plot mean reuse ratio by group for repeat 1 and repeat 2 with error bars."""
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_repeat_group_bars(
        axis,
        group_metrics,
        value_attr="mean_reuse_ratio",
        error_attr="std_reuse_ratio",
        y_label="Mean Reuse Ratio",
    )
    axis.set_ylim(0, 1)
    figure.tight_layout()
    output_path = figures_dir / "group_reuse_ratio.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_group_reuse_ratio_vs_baseline(
    group_metrics: list[GroupMetrics],
    baseline_rows: list[dict[str, float | int | str]],
    figures_dir: Path,
) -> Path:
    """Compare canonical reuse ratio against the true append-only baseline by group."""
    positions = _group_positions()
    width = 0.16
    baseline_values = _baseline_group_reuse_values(baseline_rows)
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    for offset, (repeat_index, values, label, hatch) in enumerate(
        [
            (
                1,
                [
                    _group_metric_value(group_metrics, group, 1, "mean_reuse_ratio")
                    for group in GROUP_ORDER
                ],
                "P1 Canonical",
                GROUP_COMPARISON_HATCHES["P1 Canonical"],
            ),
            (
                1,
                [baseline_values.get((group, 1), 0.0) for group in GROUP_ORDER],
                "P1 Baseline",
                GROUP_COMPARISON_HATCHES["P1 Baseline"],
            ),
            (
                2,
                [
                    _group_metric_value(group_metrics, group, 2, "mean_reuse_ratio")
                    for group in GROUP_ORDER
                ],
                "P2 Canonical",
                GROUP_COMPARISON_HATCHES["P2 Canonical"],
            ),
            (
                2,
                [baseline_values.get((group, 2), 0.0) for group in GROUP_ORDER],
                "P2 Baseline",
                GROUP_COMPARISON_HATCHES["P2 Baseline"],
            ),
        ]
    ):
        del repeat_index
        axis.bar(
            [position + (offset - 1.5) * width * 0.95 for position in positions],
            values,
            width=width,
            label=label,
            hatch=hatch,
            edgecolor="black",
            linewidth=0.8,
        )
    axis.set_xlabel("Group", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Mean Reuse Ratio", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylim(0, 1)
    axis.set_xticks(positions)
    axis.set_xticklabels([GROUP_LABELS[group] for group in GROUP_ORDER])
    _place_legend(axis, ncol=2, loc="upper right")
    _style_group_axis(axis)
    figure.tight_layout()
    output_path = figures_dir / "group_reuse_ratio_vs_baseline.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_group_new_vs_reused_nodes(group_metrics: list[GroupMetrics], figures_dir: Path) -> Path:
    """Plot mean canonical new vs reused nodes by group and repeat."""
    positions = _group_positions()
    width = 0.16
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    for offset, (repeat_index, metric_attr, label, hatch) in enumerate(
        [
            (1, "mean_canonical_new_nodes_added", "P1 New", GROUP_COMPARISON_HATCHES["P1 New"]),
            (1, "mean_canonical_reused_nodes", "P1 Reused", GROUP_COMPARISON_HATCHES["P1 Reused"]),
            (2, "mean_canonical_new_nodes_added", "P2 New", GROUP_COMPARISON_HATCHES["P2 New"]),
            (2, "mean_canonical_reused_nodes", "P2 Reused", GROUP_COMPARISON_HATCHES["P2 Reused"]),
        ]
    ):
        values = [
            _group_metric_value(group_metrics, group, repeat_index, metric_attr)
            for group in GROUP_ORDER
        ]
        axis.bar(
            [position + (offset - 1.5) * width * 0.95 for position in positions],
            values,
            width=width,
            label=label,
            hatch=hatch,
            edgecolor="black",
            linewidth=0.8,
        )
    axis.set_xlabel("Group", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Mean Node Count", fontsize=AXIS_LABEL_SIZE)
    axis.set_xticks(positions)
    axis.set_xticklabels([GROUP_LABELS[group] for group in GROUP_ORDER])
    _place_legend(axis, ncol=2, loc="upper right")
    _style_group_axis(axis)
    figure.tight_layout()
    output_path = figures_dir / "group_new_vs_reused_nodes.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_group_compression_ratio(group_metrics: list[GroupMetrics], figures_dir: Path) -> Path:
    """Plot mean compression ratio by group and repeat with error bars."""
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_repeat_group_bars(
        axis,
        group_metrics,
        value_attr="mean_compression_ratio",
        error_attr="std_compression_ratio",
        y_label="Mean Compression Ratio",
    )
    figure.tight_layout()
    output_path = figures_dir / "group_compression_ratio.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_group_new_edges_and_provenance(group_metrics: list[GroupMetrics], figures_dir: Path) -> Path:
    """Plot structural growth and provenance accumulation by group and repeat."""
    positions = _group_positions()
    width = 0.16
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    for offset, (repeat_index, metric_attr, label, hatch) in enumerate(
        [
            (1, "mean_canonical_new_edges_added", "P1 Edges", GROUP_COMPARISON_HATCHES["P1 Edges"]),
            (1, "mean_provenance_new_records", "P1 Prov", GROUP_COMPARISON_HATCHES["P1 Prov"]),
            (2, "mean_canonical_new_edges_added", "P2 Edges", GROUP_COMPARISON_HATCHES["P2 Edges"]),
            (2, "mean_provenance_new_records", "P2 Prov", GROUP_COMPARISON_HATCHES["P2 Prov"]),
        ]
    ):
        values = [
            _group_metric_value(group_metrics, group, repeat_index, metric_attr)
            for group in GROUP_ORDER
        ]
        axis.bar(
            [position + (offset - 1.5) * width * 0.95 for position in positions],
            values,
            width=width,
            label=label,
            hatch=hatch,
            edgecolor="black",
            linewidth=0.8,
        )
    axis.set_xlabel("Group", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Mean Count", fontsize=AXIS_LABEL_SIZE)
    axis.set_xticks(positions)
    axis.set_xticklabels([GROUP_LABELS[group] for group in GROUP_ORDER])
    _place_legend(axis, ncol=2, loc="upper right")
    _style_group_axis(axis)
    figure.tight_layout()
    output_path = figures_dir / "group_new_edges_and_provenance.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_canonical_vs_append_only_nodes(
    baseline_rows: list[dict[str, float | int | str]],
    metrics: list[StepMetrics],
    figures_dir: Path,
) -> Path:
    """Compare canonical node growth against the true append-only baseline."""
    x_values = [int(row["step_index"]) for row in baseline_rows]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    canonical = [int(row["canonical_total_nodes"]) for row in baseline_rows]
    append_only = [int(row["append_only_total_nodes"]) for row in baseline_rows]
    _plot_series(axis, x_values, canonical, marker="o", label="Canonical Nodes", linestyle="-")
    _plot_series(axis, x_values, append_only, marker="s", label="Append-only Nodes", linestyle="--")
    axis.fill_between(x_values, canonical, append_only, color="0.5", alpha=SAVINGS_FILL_ALPHA)
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Cumulative Nodes", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axis, loc="upper left")
    _style_axis(axis, metrics)
    figure.tight_layout()
    output_path = figures_dir / "canonical_vs_append_only_nodes.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_canonical_vs_append_only_edges(
    baseline_rows: list[dict[str, float | int | str]],
    metrics: list[StepMetrics],
    figures_dir: Path,
) -> Path:
    """Compare canonical edge growth against the true append-only baseline."""
    x_values = [int(row["step_index"]) for row in baseline_rows]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    canonical = [int(row["canonical_total_edges"]) for row in baseline_rows]
    append_only = [int(row["append_only_total_edges"]) for row in baseline_rows]
    _plot_series(axis, x_values, canonical, marker="o", label="Canonical Edges", linestyle="-")
    _plot_series(axis, x_values, append_only, marker="s", label="Append-only Edges", linestyle="--")
    axis.fill_between(x_values, canonical, append_only, color="0.5", alpha=SAVINGS_FILL_ALPHA)
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Cumulative Edges", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axis, loc="upper left")
    _style_axis(axis, metrics)
    figure.tight_layout()
    output_path = figures_dir / "canonical_vs_append_only_edges.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_node_savings_over_time(
    baseline_rows: list[dict[str, float | int | str]],
    metrics: list[StepMetrics],
    figures_dir: Path,
) -> Path:
    """Plot node savings of canonical substrate over append-only accumulation."""
    x_values = [int(row["step_index"]) for row in baseline_rows]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_series(axis, x_values, [int(row["node_savings"]) for row in baseline_rows], marker="o")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Node Savings", fontsize=AXIS_LABEL_SIZE)
    _style_axis(axis, metrics)
    figure.tight_layout()
    output_path = figures_dir / "node_savings_over_time.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_edge_savings_over_time(
    baseline_rows: list[dict[str, float | int | str]],
    metrics: list[StepMetrics],
    figures_dir: Path,
) -> Path:
    """Plot edge savings of canonical substrate over append-only accumulation."""
    x_values = [int(row["step_index"]) for row in baseline_rows]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_series(axis, x_values, [int(row["edge_savings"]) for row in baseline_rows], marker="s")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Edge Savings", fontsize=AXIS_LABEL_SIZE)
    _style_axis(axis, metrics)
    figure.tight_layout()
    output_path = figures_dir / "edge_savings_over_time.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _style_axis(axis: plt.Axes, metrics: list[StepMetrics]) -> None:
    """Apply consistent paper-friendly styling and sparse step ticks."""
    axis.grid(True, linestyle="--", linewidth=0.5, alpha=GRID_ALPHA)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    axis.set_axisbelow(True)
    axis.set_xticks(_sparse_step_ticks(len(metrics)))
    boundary = _repeat_boundary(metrics)
    if boundary is not None:
        # Repeat boundary between repeat 1 and repeat 2.
        axis.axvline(boundary, color=REPEAT_BOUNDARY_COLOR, linestyle="--", linewidth=REPEAT_BOUNDARY_WIDTH)


def _style_group_axis(axis: plt.Axes) -> None:
    """Apply the same paper-friendly styling to grouped evaluation bars."""
    axis.grid(True, linestyle="--", linewidth=0.5, alpha=GRID_ALPHA)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    axis.set_axisbelow(True)


def _sparse_step_ticks(step_count: int) -> list[int]:
    """Choose sparse x ticks so long controlled-corpus runs stay readable."""
    if step_count <= 12:
        return list(range(1, step_count + 1))
    interval = 5 if step_count > 20 else 4
    ticks = list(range(1, step_count + 1, interval))
    if ticks[-1] != step_count:
        ticks.append(step_count)
    return ticks


def _repeat_boundary(metrics: list[StepMetrics]) -> float | None:
    """Locate the separator between repeat 1 and repeat 2 after sorting."""
    previous_repeat = None
    for metric in metrics:
        if previous_repeat is not None and metric.repeat_index != previous_repeat:
            return metric.step_index - 0.5
        previous_repeat = metric.repeat_index
    return None


def _safe_std(values: list[float] | tuple[float, ...] | object) -> float:
    """Return sample standard deviation with safe zero fallback."""
    sequence = list(values)
    return stdev(sequence) if len(sequence) > 1 else 0.0


def _group_metric_value(
    group_metrics: list[GroupMetrics],
    group: str,
    repeat_index: int,
    metric_attr: str,
) -> float:
    """Read one aggregated metric by group and repeat."""
    for row in group_metrics:
        if row.group == group and row.repeat_index == repeat_index:
            return float(getattr(row, metric_attr))
    return 0.0


def _baseline_group_reuse_values(
    baseline_rows: list[dict[str, float | int | str]],
) -> dict[tuple[str, int], float]:
    """Aggregate true append-only reuse ratios by group and repeat."""
    grouped: dict[tuple[str, int], list[float]] = {}
    for row in baseline_rows:
        group = str(row["group"])
        repeat_index = int(row["repeat_index"])
        grouped.setdefault((group, repeat_index), []).append(0.0)
    return {
        key: mean(values)
        for key, values in grouped.items()
    }


def _baseline_group_reuse_stats(
    baseline_rows: list[dict[str, float | int | str]],
) -> dict[tuple[str, int], tuple[float, float]]:
    """Aggregate append-only reuse-ratio means and stds by group and repeat."""
    grouped: dict[tuple[str, int], list[float]] = {}
    for row in baseline_rows:
        group = str(row["group"])
        repeat_index = int(row["repeat_index"])
        grouped.setdefault((group, repeat_index), []).append(0.0)
    return {
        key: (mean(values), _safe_std(values))
        for key, values in grouped.items()
    }


def _cumulative_provenance_records(metrics: list[StepMetrics]) -> list[int]:
    """Compute cumulative provenance counts for plots and publication CSVs."""
    cumulative_provenance: list[int] = []
    running_total = 0
    for metric in metrics:
        running_total += metric.provenance_new_records
        cumulative_provenance.append(running_total)
    return cumulative_provenance


def _plot_repeat_group_bars(
    axis: plt.Axes,
    group_metrics: list[GroupMetrics],
    *,
    value_attr: str,
    error_attr: str,
    y_label: str,
) -> None:
    """Plot repeat-1 vs repeat-2 grouped bars with error bars for one metric."""
    positions = _group_positions()
    width = 0.24
    for offset, repeat_index in [(-0.13, 1), (0.13, 2)]:
        values = [
            _group_metric_value(group_metrics, group, repeat_index, value_attr)
            for group in GROUP_ORDER
        ]
        errors = [
            _group_metric_value(group_metrics, group, repeat_index, error_attr)
            for group in GROUP_ORDER
        ]
        axis.bar(
            [position + offset for position in positions],
            values,
            width=width,
            yerr=errors,
            capsize=3,
            label=f"P{repeat_index}",
            hatch=REPEAT_HATCHES[repeat_index],
            edgecolor="black",
            linewidth=BORDER_LINE_WIDTH,
        )
    axis.set_xlabel("Group", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel(y_label, fontsize=AXIS_LABEL_SIZE)
    axis.set_xticks(positions)
    axis.set_xticklabels([GROUP_LABELS[group] for group in GROUP_ORDER])
    _place_legend(axis, loc="upper right")
    _style_group_axis(axis)


def _group_positions() -> list[float]:
    """Return slightly expanded group positions for clearer grouped bars."""
    return [index * 1.3 for index in range(len(GROUP_ORDER))]


def _plot_series(
    axis: plt.Axes,
    x_values: list[int],
    y_values: list[float | int],
    *,
    marker: str,
    label: str | None = None,
    linestyle: str = "-",
) -> None:
    """Draw one consistently styled line series for paper figures."""
    axis.plot(
        x_values,
        y_values,
        marker=marker,
        markevery=MARK_EVERY,
        linewidth=LINE_WIDTH,
        linestyle=linestyle,
        label=label,
    )


def _place_legend(axis: plt.Axes, *, ncol: int = 1, loc: str = "upper left") -> None:
    """Place a compact legend away from dense plot content."""
    axis.legend(
        fontsize=LEGEND_SIZE,
        ncol=ncol,
        loc=loc,
        frameon=True,
        borderpad=0.3,
        handlelength=1.6,
    )


if __name__ == "__main__":
    raise SystemExit(main())
