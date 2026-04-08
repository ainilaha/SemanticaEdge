"""python3 scripts/plot_diagnostics.py"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "qwen" / "summary.json"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "qwen" / "plots"
FIGURE_SIZE = (5, 4)
STACK_HATCHES = ["//", "\\\\", "xx", "..", "++", "--", "oo", "**"]
GROUPED_BAR_HATCHES = {
    "New Nodes": "//",
    "Reused Nodes": "\\\\",
}


def main() -> int:
    """Generate the four diagnostic PDFs from the Qwen summary artifact."""
    plt.style.use("seaborn-v0_8-whitegrid")
    summary = _load_summary(SUMMARY_PATH)
    documents = summary.get("documents", [])
    if not documents:
        raise SystemExit(f"No documents found in {SUMMARY_PATH}")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    labels = [_document_run_label(document) for document in documents]
    saved_paths = [
        _plot_new_vs_reused_nodes(documents, labels),
        _plot_global_graph_growth(documents),
        _plot_relation_distribution(documents, labels),
        _plot_unit_type_distribution(documents, labels),
    ]

    for path in saved_paths:
        print(path)
    return 0


def _load_summary(path: Path) -> dict[str, object]:
    """Load the summary JSON payload from disk."""
    if not path.exists():
        raise SystemExit(f"Missing summary file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _document_run_label(document: dict[str, object]) -> str:
    """Build a compact x-axis label for one document run."""
    document_id = str(document.get("document_id", "unknown"))
    repeat_index = document.get("repeat_index")
    if repeat_index is None:
        return document_id
    return f"{document_id}-r{repeat_index}"


def _plot_new_vs_reused_nodes(documents: list[dict[str, object]], labels: list[str]) -> Path:
    """Plot grouped bars for new versus reused global nodes."""
    positions = list(range(len(documents)))
    width = 0.4
    new_nodes = [int(document.get("global_new_nodes_added") or 0) for document in documents]
    reused_nodes = [int(document.get("global_reused_nodes") or 0) for document in documents]

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.bar(
        [position - width / 2 for position in positions],
        new_nodes,
        width=width,
        label="New Nodes",
        hatch=GROUPED_BAR_HATCHES["New Nodes"],
        edgecolor="black",
        linewidth=0.8,
    )
    axis.bar(
        [position + width / 2 for position in positions],
        reused_nodes,
        width=width,
        label="Reused Nodes",
        hatch=GROUPED_BAR_HATCHES["Reused Nodes"],
        edgecolor="black",
        linewidth=0.8,
    )
    axis.set_xlabel("Document Run")
    axis.set_ylabel("Count")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.legend()
    _style_axis(axis)
    figure.tight_layout()

    output_path = PLOTS_DIR / "new_vs_reused_nodes.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_global_graph_growth(documents: list[dict[str, object]]) -> Path:
    """Plot global graph growth across processing steps."""
    steps = list(range(1, len(documents) + 1))
    total_nodes = [int(document.get("global_total_nodes") or 0) for document in documents]
    total_edges = [int(document.get("global_total_edges") or 0) for document in documents]

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.plot(steps, total_nodes, marker="o", linewidth=1.5, label="Global Nodes")
    axis.plot(steps, total_edges, marker="s", linewidth=1.5, label="Global Edges")
    axis.set_xlabel("Processing Step")
    axis.set_ylabel("Count")
    axis.legend()
    _style_axis(axis)
    figure.tight_layout()

    output_path = PLOTS_DIR / "global_graph_growth.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_relation_distribution(documents: list[dict[str, object]], labels: list[str]) -> Path:
    """Plot stacked relation counts per document run."""
    categories = _ordered_keys(documents, "relation_distribution")
    positions = list(range(len(documents)))
    baseline = [0] * len(documents)

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    hatch_map = _category_hatch_map(categories)
    for category in categories:
        values = [int(_distribution_value(document, "relation_distribution", category)) for document in documents]
        axis.bar(
            positions,
            values,
            bottom=baseline,
            label=category,
            hatch=hatch_map[category],
            edgecolor="black",
            linewidth=0.8,
        )
        baseline = [current + value for current, value in zip(baseline, values)]

    axis.set_xlabel("Document Run")
    axis.set_ylabel("Number of Links")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=45, ha="right")
    if categories:
        axis.legend()
    _style_axis(axis)
    figure.tight_layout()

    output_path = PLOTS_DIR / "relation_distribution.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _plot_unit_type_distribution(documents: list[dict[str, object]], labels: list[str]) -> Path:
    """Plot stacked unit-type counts per document run."""
    categories = _ordered_keys(documents, "unit_type_distribution")
    positions = list(range(len(documents)))
    baseline = [0] * len(documents)

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    hatch_map = _category_hatch_map(categories)
    for category in categories:
        values = [int(_distribution_value(document, "unit_type_distribution", category)) for document in documents]
        axis.bar(
            positions,
            values,
            bottom=baseline,
            label=category,
            hatch=hatch_map[category],
            edgecolor="black",
            linewidth=0.8,
        )
        baseline = [current + value for current, value in zip(baseline, values)]

    axis.set_xlabel("Document Run")
    axis.set_ylabel("Number of Units")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=45, ha="right")
    if categories:
        axis.legend()
    _style_axis(axis)
    figure.tight_layout()

    output_path = PLOTS_DIR / "unit_type_distribution.pdf"
    figure.savefig(output_path, format="pdf")
    plt.close(figure)
    return output_path


def _ordered_keys(documents: list[dict[str, object]], field_name: str) -> list[str]:
    """Collect distribution keys in first-seen order from the summary."""
    ordered_keys: list[str] = []
    seen: set[str] = set()
    for document in documents:
        distribution = document.get(field_name, {})
        if not isinstance(distribution, dict):
            continue
        for key in distribution:
            if key not in seen:
                seen.add(key)
                ordered_keys.append(str(key))
    return ordered_keys


def _distribution_value(document: dict[str, object], field_name: str, key: str) -> int:
    """Read one distribution value while tolerating missing keys."""
    distribution = document.get(field_name, {})
    if not isinstance(distribution, dict):
        return 0
    return int(distribution.get(key, 0) or 0)


def _category_hatch_map(categories: list[str]) -> dict[str, str]:
    """Assign a stable hatch pattern to each stacked-bar category."""
    return {
        category: STACK_HATCHES[index % len(STACK_HATCHES)]
        for index, category in enumerate(categories)
    }


def _style_axis(axis: plt.Axes) -> None:
    """Apply publication-oriented axis styling without altering data logic."""
    axis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


if __name__ == "__main__":
    raise SystemExit(main())
