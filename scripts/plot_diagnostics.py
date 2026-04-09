"""python3 scripts/plot_diagnostics.py --summary outputs/qwen/summary.json"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "qwen" / "summary.json"
FIGURE_SIZE = (5, 4)
AXIS_LABEL_SIZE = 11
TICK_LABEL_SIZE = 9
LEGEND_SIZE = 8
LINE_WIDTH = 1.5
MARK_EVERY = 5
BAR_HATCHES = {
    "Canonical New Nodes": "//",
    "Canonical Reused Nodes": "\\\\",
}


@dataclass(slots=True)
class StepMetrics:
    """Metrics for one ordered document-processing step."""

    step_index: int
    repeat_index: int
    document_id: str
    units: int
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


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for diagnostic plotting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    return parser


def main() -> int:
    """Generate publication-quality diagnostic figures from a run summary."""
    plt.style.use("seaborn-v0_8-whitegrid")
    args = build_parser().parse_args()
    summary = _load_summary(args.summary)
    metrics = _build_step_metrics(summary)
    if not metrics:
        raise SystemExit(f"No document records found in {args.summary}")

    figures_dir = args.summary.parent / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = [
        _plot_canonical_new_vs_reused_nodes(metrics, figures_dir),
        _plot_canonical_graph_growth(metrics, figures_dir),
        _plot_provenance_vs_structure(metrics, figures_dir),
        _plot_reuse_ratio_over_time(metrics, figures_dir),
        _plot_compression_ratio_over_time(metrics, figures_dir),
        _plot_canonical_density_over_time(metrics, figures_dir),
        _write_metrics_table(metrics, figures_dir),
    ]

    for path in saved_paths:
        print(path)
    return 0


def _load_summary(path: Path) -> dict[str, object]:
    """Load the experiment summary JSON."""
    if not path.exists():
        raise SystemExit(f"Missing summary file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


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
                units=units,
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


def _plot_canonical_new_vs_reused_nodes(metrics: list[StepMetrics], figures_dir: Path) -> Path:
    """Plot grouped canonical new-vs-reused node counts over processing steps."""
    x_values = [metric.step_index for metric in metrics]
    width = 0.4
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.bar(
        [x_value - width / 2 for x_value in x_values],
        [metric.canonical_new_nodes_added for metric in metrics],
        width=width,
        label="Canonical New Nodes",
        hatch=BAR_HATCHES["Canonical New Nodes"],
        edgecolor="black",
        linewidth=0.8,
    )
    axis.bar(
        [x_value + width / 2 for x_value in x_values],
        [metric.canonical_reused_nodes for metric in metrics],
        width=width,
        label="Canonical Reused Nodes",
        hatch=BAR_HATCHES["Canonical Reused Nodes"],
        edgecolor="black",
        linewidth=0.8,
    )
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Node Count", fontsize=AXIS_LABEL_SIZE)
    axis.legend(fontsize=LEGEND_SIZE)
    _style_axis(axis, metrics)
    figure.tight_layout()
    output_path = figures_dir / "canonical_new_vs_reused_nodes.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_canonical_graph_growth(metrics: list[StepMetrics], figures_dir: Path) -> Path:
    """Plot cumulative canonical node and edge growth over processing steps."""
    x_values = [metric.step_index for metric in metrics]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.plot(
        x_values,
        [metric.canonical_total_nodes for metric in metrics],
        marker="o",
        markevery=MARK_EVERY,
        linewidth=LINE_WIDTH,
        label="Canonical Nodes",
    )
    axis.plot(
        x_values,
        [metric.canonical_total_edges for metric in metrics],
        marker="s",
        markevery=MARK_EVERY,
        linewidth=LINE_WIDTH,
        label="Canonical Edges",
    )
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Cumulative Count", fontsize=AXIS_LABEL_SIZE)
    axis.legend(fontsize=LEGEND_SIZE)
    _style_axis(axis, metrics)
    figure.tight_layout()
    output_path = figures_dir / "canonical_graph_growth.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_provenance_vs_structure(metrics: list[StepMetrics], figures_dir: Path) -> Path:
    """Plot cumulative provenance growth against cumulative canonical edges."""
    x_values = [metric.step_index for metric in metrics]
    cumulative_provenance: list[int] = []
    running_total = 0
    for metric in metrics:
        running_total += metric.provenance_new_records
        cumulative_provenance.append(running_total)

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.plot(
        x_values,
        cumulative_provenance,
        marker="^",
        markevery=MARK_EVERY,
        linewidth=LINE_WIDTH,
        label="Cumulative Provenance",
    )
    axis.plot(
        x_values,
        [metric.canonical_total_edges for metric in metrics],
        marker="s",
        markevery=MARK_EVERY,
        linewidth=LINE_WIDTH,
        label="Canonical Edges",
    )
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Cumulative Count", fontsize=AXIS_LABEL_SIZE)
    axis.legend(fontsize=LEGEND_SIZE)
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
    axis.plot(
        x_values,
        [metric.reuse_ratio for metric in metrics],
        marker="o",
        markevery=MARK_EVERY,
        linewidth=LINE_WIDTH,
        label="Reuse Ratio",
    )
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Reuse Ratio", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylim(0, 1)
    axis.legend(fontsize=LEGEND_SIZE)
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
    axis.plot(
        x_values,
        [metric.compression_ratio for metric in metrics],
        marker="D",
        markevery=MARK_EVERY,
        linewidth=LINE_WIDTH,
        label="Compression Ratio",
    )
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel(r"Compression Ratio ($\rho_t$)", fontsize=AXIS_LABEL_SIZE)
    axis.legend(fontsize=LEGEND_SIZE)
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
    axis.plot(
        x_values,
        [metric.canonical_density for metric in metrics],
        marker="v",
        markevery=MARK_EVERY,
        linewidth=LINE_WIDTH,
        label="Canonical Density",
    )
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Canonical Density", fontsize=AXIS_LABEL_SIZE)
    axis.legend(fontsize=LEGEND_SIZE)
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


def _style_axis(axis: plt.Axes, metrics: list[StepMetrics]) -> None:
    """Apply consistent paper-friendly styling and sparse step ticks."""
    axis.grid(True, linestyle="--", linewidth=0.5, alpha=0.25)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    axis.set_axisbelow(True)
    axis.set_xticks(_sparse_step_ticks(len(metrics)))
    boundary = _repeat_boundary(metrics)
    if boundary is not None:
        # Repeat boundary between repeat 1 and repeat 2.
        axis.axvline(boundary, color="0.75", linestyle="--", linewidth=0.6)
        ymax = axis.get_ylim()[1]
        axis.text(
            boundary + 0.2,
            ymax * 0.96,
            "repeat boundary",
            color="0.55",
            fontsize=8,
            va="top",
        )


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


if __name__ == "__main__":
    raise SystemExit(main())
