"""Generate cross-model structural comparison figures from completed summaries.

Example:
python3 scripts/plot_cross_model_results.py \
  --models qwen-max gpt-4o gpt-5.2 \
  --output-root outputs \
  --output-dir outputs/figures/cross_model
"""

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

CONDITIONS = ["canonical_full", "canonical_weak", "append_only"]
CONDITION_LABELS = {
    "canonical_full": "Full",
    "canonical_weak": "Weak",
    "append_only": "Append-only",
}
GROUP_ORDER = ["core", "paraphrase", "updates", "boundary"]
GROUP_LABELS = {
    "core": "Core",
    "paraphrase": "Paraphrase",
    "updates": "Updates",
    "boundary": "Boundary",
}
FIGURE_SIZE = (5, 4)
PANEL_FIGURE_SIZE = (9, 3.2)
HATCHES = ["//", "\\\\", "..", "xx", "--"]
MARKERS = ["o", "s", "^"]
LINESTYLES = {
    "canonical_full": "-",
    "canonical_weak": "--",
    "append_only": ":",
}
CONDITION_COLORS = {
    "canonical_full": "#4C78A8",
    "canonical_weak": "#F58518",
    "append_only": "#9E9E9E",
}
ANNOTATION_FONTSIZE = 8
ANNOTATION_PAD_FRAC = 0.025
MODEL_PANEL_LABELS = {
    "gpt-4o": "(a) GPT-4o",
    "gpt-5.2": "(b) GPT-5.2",
    "qwen-max": "(c) Qwen-max",
}


@dataclass(frozen=True, slots=True)
class RunMetrics:
    """Compact condition-level metrics extracted from one summary."""

    model: str
    condition: str
    path: Path
    final_nodes: int
    final_edges: int
    total_reused_nodes: int
    total_new_nodes: int
    reuse_ratio: float
    document_count: int
    repeat: int
    dataset: str


def build_parser() -> argparse.ArgumentParser:
    """Build the cross-model plotting CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["qwen-max", "gpt-4o", "gpt-5.2"])
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures/cross_model"))
    return parser


def main() -> int:
    """Load model summaries, validate them, and generate cross-model outputs."""
    args = build_parser().parse_args()
    plt.style.use("seaborn-v0_8-whitegrid")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = _load_all_summaries(args.models, args.output_root)
    _validate_cross_model_alignment(summaries)

    metrics = [_extract_run_metrics(model, condition, summary, path) for model, condition, summary, path in summaries]
    group_rows = _compute_group_reuse_rows(summaries)
    summary_rows = _metrics_to_rows(metrics)

    csv_paths = [
        _write_csv(output_dir / "cross_model_summary.csv", summary_rows),
        _write_csv(output_dir / "cross_model_group_reuse.csv", group_rows),
    ]
    figure_paths = [
        _plot_final_nodes(metrics, output_dir),
        _plot_reuse_ratio(metrics, output_dir),
        _plot_node_savings(metrics, output_dir),
        _plot_group_reuse(group_rows, output_dir),
        _plot_node_growth_panels(summaries, output_dir),
    ]

    print("generated_cross_model_figures:")
    for path in figure_paths:
        print(path)
    print("generated_cross_model_csv:")
    for path in csv_paths:
        print(path)
    return 0


def _load_all_summaries(models: list[str], output_root: Path) -> list[tuple[str, str, dict[str, object], Path]]:
    """Load all required model/condition summaries from model-based output paths."""
    loaded: list[tuple[str, str, dict[str, object], Path]] = []
    missing: list[Path] = []
    for model in models:
        for condition in CONDITIONS:
            path = output_root / model / condition / "summary.json"
            if not path.exists():
                missing.append(path)
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload.get("documents"), list) or not payload["documents"]:
                raise SystemExit(f"Summary has no document records: {path}")
            loaded.append((model, condition, payload, path))
    if missing:
        lines = "\n".join(str(path) for path in missing)
        raise SystemExit(f"Missing required summaries:\n{lines}")
    return loaded


def _validate_cross_model_alignment(summaries: list[tuple[str, str, dict[str, object], Path]]) -> None:
    """Ensure all summaries describe the same dataset, repeat count, and document order."""
    reference_keys: list[tuple[int, str]] | None = None
    reference_dataset: str | None = None
    reference_repeat: int | None = None
    for model, condition, summary, path in summaries:
        dataset = str(summary.get("dataset"))
        repeat = int(summary.get("repeat", 0))
        docs = summary.get("documents")
        if not isinstance(docs, list):
            raise SystemExit(f"Invalid documents field in {path}")
        keys = [(int(doc.get("repeat_index", 0)), str(doc.get("document_id"))) for doc in docs if isinstance(doc, dict)]
        if reference_keys is None:
            reference_keys = keys
            reference_dataset = dataset
            reference_repeat = repeat
            continue
        if dataset != reference_dataset:
            raise SystemExit(f"Dataset mismatch for {model}/{condition}: {dataset} != {reference_dataset}")
        if repeat != reference_repeat:
            raise SystemExit(f"Repeat mismatch for {model}/{condition}: {repeat} != {reference_repeat}")
        if keys != reference_keys:
            raise SystemExit(f"Document order mismatch for {model}/{condition}: {path}")


def _extract_run_metrics(model: str, condition: str, summary: dict[str, object], path: Path) -> RunMetrics:
    """Extract condition-level metrics from one summary."""
    docs = summary["documents"]
    assert isinstance(docs, list)
    final_doc = docs[-1]
    assert isinstance(final_doc, dict)
    totals = summary.get("batch_totals", {})
    if not isinstance(totals, dict):
        raise SystemExit(f"Missing batch_totals in {path}")

    if condition == "append_only":
        final_nodes = int(final_doc.get("append_only_total_nodes", 0))
        final_edges = int(final_doc.get("append_only_total_edges", 0))
        reused = int(totals.get("total_reused_nodes", 0))
        new = int(totals.get("total_new_nodes", 0))
    else:
        final_nodes = int(final_doc.get("canonical_total_nodes", 0))
        final_edges = int(final_doc.get("canonical_total_edges", 0))
        reused = int(totals.get("total_canonical_reused_nodes", 0))
        new = int(totals.get("total_canonical_new_nodes", 0))

    if condition == "append_only" and reused != 0:
        raise SystemExit(f"Append-only summary reports nonzero reuse: {path}")
    reuse_ratio = reused / (reused + new) if reused + new else 0.0
    return RunMetrics(
        model=model,
        condition=condition,
        path=path,
        final_nodes=final_nodes,
        final_edges=final_edges,
        total_reused_nodes=reused,
        total_new_nodes=new,
        reuse_ratio=reuse_ratio,
        document_count=int(summary.get("document_count", len(docs))),
        repeat=int(summary.get("repeat", 0)),
        dataset=str(summary.get("dataset")),
    )


def _compute_group_reuse_rows(summaries: list[tuple[str, str, dict[str, object], Path]]) -> list[dict[str, object]]:
    """Compute mean reuse ratio by model, condition, and document group."""
    rows: list[dict[str, object]] = []
    for model, condition, summary, _path in summaries:
        by_group: dict[str, list[float]] = {group: [] for group in GROUP_ORDER}
        docs = summary["documents"]
        assert isinstance(docs, list)
        for doc in docs:
            if not isinstance(doc, dict):
                continue
            group = _infer_group(str(doc.get("document_id", "")))
            if group not in by_group:
                continue
            if condition == "append_only":
                reused = int(doc.get("append_only_reused_nodes", 0) or 0)
                new = int(doc.get("append_only_new_nodes_added", 0) or 0)
            else:
                reused = int(doc.get("canonical_reused_nodes", 0) or 0)
                new = int(doc.get("canonical_new_nodes_added", 0) or 0)
            by_group[group].append(reused / (reused + new) if reused + new else 0.0)
        for group in GROUP_ORDER:
            values = by_group[group]
            rows.append(
                {
                    "model": model,
                    "condition": condition,
                    "group": group,
                    "mean_reuse_ratio": round(mean(values), 6) if values else 0.0,
                    "std_reuse_ratio": round(stdev(values), 6) if len(values) > 1 else 0.0,
                    "document_count": len(values),
                }
            )
    return rows


def _infer_group(document_id: str) -> str:
    """Infer controlled-corpus group from the document id prefix."""
    prefix = document_id[:1].lower()
    if prefix == "a":
        return "core"
    if prefix == "b":
        return "paraphrase"
    if prefix == "c":
        return "updates"
    if prefix == "d":
        return "boundary"
    return "unknown"


def _metrics_to_rows(metrics: list[RunMetrics]) -> list[dict[str, object]]:
    """Convert extracted metrics to CSV rows."""
    append_by_model = {item.model: item for item in metrics if item.condition == "append_only"}
    rows: list[dict[str, object]] = []
    for item in metrics:
        append_nodes = append_by_model[item.model].final_nodes
        node_savings = append_nodes - item.final_nodes if item.condition != "append_only" else 0
        node_reduction_pct = _node_reduction_percent(item, append_by_model)
        rows.append(
            {
                "model": item.model,
                "condition": item.condition,
                "final_nodes": item.final_nodes,
                "final_edges": item.final_edges,
                "total_reused_nodes": item.total_reused_nodes,
                "total_new_nodes": item.total_new_nodes,
                "reuse_ratio": round(item.reuse_ratio, 6),
                "reuse_ratio_pct": round(item.reuse_ratio * 100.0, 6),
                "node_savings_vs_append": node_savings,
                "node_reduction_pct": round(node_reduction_pct, 6),
                "node_reduction_pct_display": _format_percent(node_reduction_pct),
                "document_count": item.document_count,
                "repeat": item.repeat,
                "dataset": item.dataset,
                "summary_path": str(item.path),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    """Write dictionaries to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _plot_final_nodes(metrics: list[RunMetrics], output_dir: Path) -> Path:
    """Plot final node counts by model and condition."""
    path = output_dir / "cross_model_final_nodes.pdf"
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    _grouped_condition_bars(
        ax,
        metrics,
        value_getter=lambda item: item.final_nodes,
        ylabel="Final Nodes",
    )
    _save(fig, path)
    return path


def _plot_reuse_ratio(metrics: list[RunMetrics], output_dir: Path) -> Path:
    """Plot condition-level reuse ratio by model as percentages."""
    path = output_dir / "cross_model_reuse_ratio.pdf"
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    _grouped_condition_bars(
        ax,
        metrics,
        value_getter=lambda item: item.reuse_ratio * 100.0,
        ylabel="Reuse Ratio (%)",
    )
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _pos: f"{value:.0f}%"))
    _save(fig, path)
    return path


def _plot_node_savings(metrics: list[RunMetrics], output_dir: Path) -> Path:
    """Plot percent node savings relative to each model's append-only baseline."""
    path = output_dir / "cross_model_node_savings_vs_append.pdf"
    append_by_model = {item.model: item for item in metrics if item.condition == "append_only"}
    canonical_metrics = [item for item in metrics if item.condition != "append_only"]
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    _grouped_condition_bars(
        ax,
        canonical_metrics,
        value_getter=lambda item: _node_reduction_percent(item, append_by_model),
        ylabel="Node Reduction vs Append-only (%)",
        label_getter=lambda item: _node_reduction_positive_label(item, append_by_model),
    )
    ax.axhline(0, color="0.35", linewidth=0.8, linestyle="--")
    ax.text(
        0.01,
        0.03,
        "Append-only baseline",
        transform=ax.transAxes,
        fontsize=ANNOTATION_FONTSIZE,
        color="0.25",
        ha="left",
        va="bottom",
    )
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _pos: f"{value:.0f}%"))
    _save(fig, path)
    return path


def _plot_group_reuse(rows: list[dict[str, object]], output_dir: Path) -> Path:
    """Plot canonical-full group reuse across models as percentages."""
    path = output_dir / "cross_model_group_reuse_full.pdf"
    models = sorted({str(row["model"]) for row in rows})
    condition = "canonical_full"
    width = 0.22
    x_positions = list(range(len(GROUP_ORDER)))
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    for index, model in enumerate(models):
        values = [
            float(next((row["mean_reuse_ratio"] for row in rows if row["model"] == model and row["condition"] == condition and row["group"] == group), 0.0)) * 100.0
            for group in GROUP_ORDER
        ]
        offset = (index - (len(models) - 1) / 2) * width
        bars = ax.bar(
            [x + offset for x in x_positions],
            values,
            width=width,
            label=model,
            hatch=HATCHES[index % len(HATCHES)],
            edgecolor="black",
            linewidth=0.7,
        )
        _annotate_bars(ax, bars, [f"{value:.0f}%" for value in values])
    ax.set_xticks(x_positions)
    ax.set_xticklabels([GROUP_LABELS[group] for group in GROUP_ORDER])
    ax.set_ylabel("Mean Reuse Ratio (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _pos: f"{value:.0f}%"))
    _style_axis(ax)
    ax.legend(fontsize=8, ncol=1, frameon=True)
    _save(fig, path)
    return path


def _plot_node_growth_panels(
    summaries: list[tuple[str, str, dict[str, object], Path]],
    output_dir: Path,
) -> Path:
    """Plot cumulative node growth for each model with one panel per model."""
    path = output_dir / "cross_model_node_growth_panels.pdf"
    models = _ordered_models([model for model, _condition, _summary, _path in summaries])
    series = {(model, condition): _extract_node_series(condition, summary) for model, condition, summary, _path in summaries}
    max_steps = max((len(values) for values in series.values()), default=0)
    if max_steps == 0:
        raise SystemExit("Cannot plot node growth panels: all summaries are empty.")

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(models),
        figsize=PANEL_FIGURE_SIZE,
        sharey=True,
    )
    if len(models) == 1:
        axes = [axes]  # type: ignore[list-item]

    for axis_index, (ax, model) in enumerate(zip(axes, models, strict=True)):
        for condition_index, condition in enumerate(CONDITIONS):
            values = series[(model, condition)]
            steps = list(range(1, len(values) + 1))
            ax.plot(
                steps,
                values,
                label=CONDITION_LABELS[condition],
                linestyle=LINESTYLES[condition],
                marker=MARKERS[condition_index % len(MARKERS)],
                markevery=5,
                linewidth=1.5,
                markersize=4,
            )
        ax.text(
            0.02,
            0.88,
            MODEL_PANEL_LABELS.get(model, model),
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            ha="left",
            va="top",
        )
        if axis_index == 0:
            ax.set_ylabel("Cumulative Nodes")
        else:
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        ax.set_xlim(1, max_steps)
        _style_axis(ax)

    tick_step = 5
    ticks = list(range(1, max_steps + 1, tick_step))
    if max_steps not in ticks:
        ticks.append(max_steps)
    for ax in axes:
        ax.set_xticks(ticks)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        fontsize=8,
        frameon=True,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.supxlabel("Processing Step", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(path, format="pdf")
    plt.close(fig)
    return path


def _extract_node_series(condition: str, summary: dict[str, object]) -> list[int]:
    """Extract cumulative node totals, carrying forward the last value on failed steps."""
    docs = summary.get("documents")
    if not isinstance(docs, list):
        raise SystemExit("Summary is missing a valid documents list.")
    field = "append_only_total_nodes" if condition == "append_only" else "canonical_total_nodes"
    increment_field = "append_only_new_nodes_added" if condition == "append_only" else "canonical_new_nodes_added"
    values: list[int] = []
    running_total = 0
    for doc in docs:
        if not isinstance(doc, dict):
            raise SystemExit("Summary documents must be objects.")
        total_value = doc.get(field)
        if total_value is not None:
            running_total = int(total_value)
        else:
            increment_value = doc.get(increment_field)
            if increment_value is not None:
                running_total += int(increment_value)
        values.append(running_total)
    return values


def _ordered_models(models: list[str]) -> list[str]:
    """Return a stable paper-oriented model order while preserving unknown models."""
    preferred = ["gpt-4o", "gpt-5.2", "qwen-max"]
    unique = list(dict.fromkeys(models))
    ordered = [model for model in preferred if model in unique]
    ordered.extend(model for model in unique if model not in ordered)
    return ordered


def _node_reduction_fraction(item: RunMetrics, append_by_model: dict[str, RunMetrics]) -> float:
    """Return node reduction relative to the model's append-only baseline as a fraction."""
    append_nodes = append_by_model[item.model].final_nodes
    if item.condition == "append_only" or append_nodes <= 0:
        return 0.0
    return (append_nodes - item.final_nodes) / append_nodes


def _node_reduction_percent(item: RunMetrics, append_by_model: dict[str, RunMetrics]) -> float:
    """Return node reduction relative to append-only as a percentage."""
    return _node_reduction_fraction(item, append_by_model) * 100.0


def _node_reduction_label(item: RunMetrics, append_by_model: dict[str, RunMetrics]) -> str:
    """Return signed node-reduction labels for final-node bars."""
    if item.condition == "append_only":
        return "0%"
    return f"-{_format_percent(_node_reduction_percent(item, append_by_model))}"


def _node_reduction_positive_label(item: RunMetrics, append_by_model: dict[str, RunMetrics]) -> str:
    """Return unsigned percent labels for node-savings bars."""
    return _format_percent(_node_reduction_percent(item, append_by_model))


def _format_percent(value: float) -> str:
    """Format a percentage consistently across plots and tables."""
    return f"{value:.1f}%"


def _annotate_bars(ax: plt.Axes, bars, labels: list[str]) -> None:
    """Add compact labels above bars and pad the y-axis to keep labels readable."""
    heights = [float(bar.get_height()) for bar in bars]
    _, current_top = ax.get_ylim()
    max_height = max(heights, default=0.0)
    base_top = max(current_top, max_height, 1.0)
    pad = base_top * ANNOTATION_PAD_FRAC
    for bar, label, height in zip(bars, labels, heights, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + pad,
            label,
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_FONTSIZE,
            rotation=0,
        )
    ax.set_ylim(top=max(current_top, max_height + pad * 4))


def _grouped_condition_bars(
    ax: plt.Axes,
    metrics: list[RunMetrics],
    *,
    value_getter,
    ylabel: str,
    label_getter=None,
) -> None:
    """Draw grouped bars with model groups and condition bars."""
    models = sorted({item.model for item in metrics})
    conditions = [condition for condition in CONDITIONS if any(item.condition == condition for item in metrics)]
    width = min(0.22, 0.75 / max(1, len(conditions)))
    x_positions = list(range(len(models)))
    by_key = {(item.model, item.condition): item for item in metrics}
    for index, condition in enumerate(conditions):
        condition_metrics = [by_key[(model, condition)] for model in models]
        values = [value_getter(item) for item in condition_metrics]
        offset = (index - (len(conditions) - 1) / 2) * width
        bars = ax.bar(
            [x + offset for x in x_positions],
            values,
            width=width,
            label=CONDITION_LABELS[condition],
            color=CONDITION_COLORS.get(condition),
            hatch=HATCHES[index % len(HATCHES)],
            edgecolor="black",
            linewidth=0.7,
        )
        if label_getter is not None:
            _annotate_bars(ax, bars, [str(label_getter(item)) for item in condition_metrics])
    ax.set_xticks(x_positions)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    _style_axis(ax)
    ax.legend(fontsize=8, ncol=1, frameon=True)


def _style_axis(ax: plt.Axes) -> None:
    """Apply consistent paper-style axes."""
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=9)
    ax.xaxis.label.set_size(11)
    ax.yaxis.label.set_size(11)


def _save(fig: plt.Figure, path: Path) -> None:
    """Save a PDF figure with tight layout."""
    fig.tight_layout()
    fig.savefig(path, format="pdf")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
