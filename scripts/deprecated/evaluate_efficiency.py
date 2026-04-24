"""Compute retrieval-vs-substrate efficiency proxies from a canonical run summary.

Example:
python3 scripts/evaluate_efficiency.py \
  --summary outputs/qwen-max/canonical_full/summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.output_paths import legacy_run_summary_candidates

DEFAULT_SUMMARY = Path("outputs/qwen-max/canonical_full/summary.json")
DEFAULT_OUTPUT_DIR = Path("outputs/figures/main")
DEFAULT_RETRIEVAL_TOKENS_PER_UNIT = 100
DEFAULT_NEW_NODE_COST = 100
DEFAULT_REUSED_NODE_COST = 20
DEFAULT_NEW_EDGE_COST = 10
FIGURE_SIZE = (5, 4)
AXIS_LABEL_SIZE = 11
TICK_LABEL_SIZE = 9
LEGEND_SIZE = 8
LINE_WIDTH = 1.5
MARK_EVERY = 5
GRID_ALPHA = 0.22
REPEAT_BOUNDARY_COLOR = "0.78"
REPEAT_BOUNDARY_WIDTH = 0.6
CSV_OUTPUT = "efficiency_comparison.csv"
AMORTIZED_FIGURE = "amortized_cost_over_time.pdf"
CUMULATIVE_RATIO_FIGURE = "cumulative_efficiency_ratio.pdf"
COMPONENTS_FIGURE = "substrate_cost_components.pdf"


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the efficiency evaluation script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--new-node-cost", type=int, default=DEFAULT_NEW_NODE_COST)
    parser.add_argument("--reused-node-cost", type=int, default=DEFAULT_REUSED_NODE_COST)
    parser.add_argument("--new-edge-cost", type=int, default=DEFAULT_NEW_EDGE_COST)
    parser.add_argument("--retrieval-tokens-per-unit", type=int, default=DEFAULT_RETRIEVAL_TOKENS_PER_UNIT)
    return parser


def main() -> int:
    """Load the summary, compute efficiency proxies, and write outputs."""
    plt.style.use("seaborn-v0_8-whitegrid")
    args = build_parser().parse_args()
    summary_path = _resolve_summary_path(args.summary)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = _build_rows(
        summary,
        retrieval_tokens_per_unit=args.retrieval_tokens_per_unit,
        new_node_cost=args.new_node_cost,
        reused_node_cost=args.reused_node_cost,
        new_edge_cost=args.new_edge_cost,
    )
    if not rows:
        raise SystemExit(f"No document records found in {summary_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = _write_csv(args.output_dir / CSV_OUTPUT, rows)
    amortized_path = _plot_amortized_cost_over_time(args.output_dir / AMORTIZED_FIGURE, rows)
    cumulative_ratio_path = _plot_cumulative_efficiency_ratio(args.output_dir / CUMULATIVE_RATIO_FIGURE, rows)
    components_path = _plot_substrate_cost_components(args.output_dir / COMPONENTS_FIGURE, rows)

    nonzero_ratios = [float(row["efficiency_ratio"]) for row in rows if float(row["substrate_cost"]) > 0]
    if nonzero_ratios and len({round(value, 9) for value in nonzero_ratios}) == 1:
        print("warning: efficiency_ratio is constant across all nonzero steps")

    print(f"summary_path: {summary_path}")
    print(f"csv_output: {csv_path}")
    print(f"plot_output: {amortized_path}")
    print(f"plot_output: {cumulative_ratio_path}")
    print(f"plot_output: {components_path}")
    return 0


def _resolve_summary_path(path: Path) -> Path:
    """Resolve the requested summary path, with old/new layout fallbacks."""
    if path.exists():
        return path

    relative = path
    try:
        relative = path.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        pass

    if relative in {
        Path("outputs/qwen/runs/canonical_full/summary.json"),
        Path("outputs/qwen/canonical_full/summary.json"),
    }:
        candidate = PROJECT_ROOT / "outputs/qwen-max/canonical_full/summary.json"
        if candidate.exists():
            print(f"warning: using model-based summary path {candidate} for missing {path}")
            return candidate

    if relative == Path("outputs/qwen-max/canonical_full/summary.json"):
        for candidate in legacy_run_summary_candidates(
            PROJECT_ROOT / "outputs",
            backend="qwen",
            merge_mode="canonical",
            canonicalization_mode="full",
            prompt_mode="full",
        ):
            if candidate.exists():
                print(f"warning: using legacy summary path {candidate} for missing {path}")
                return candidate

    raise SystemExit(f"Missing summary file: {path}")


def _build_rows(
    summary: dict[str, object],
    *,
    retrieval_tokens_per_unit: int,
    new_node_cost: int,
    reused_node_cost: int,
    new_edge_cost: int,
) -> list[dict[str, int | float | str]]:
    """Build per-step efficiency rows from ordered summary documents."""
    documents = summary.get("documents")
    if not isinstance(documents, list):
        return []

    ordered = sorted(
        (document for document in documents if isinstance(document, dict)),
        key=lambda document: (
            int(document.get("repeat_index", 0) or 0),
            str(document.get("document_id", "")),
        ),
    )
    if not ordered:
        return []

    doc_text_map = _build_document_text_map(summary)
    rows: list[dict[str, int | float | str]] = []
    cumulative_retrieval_cost = 0
    cumulative_substrate_cost = 0

    for step_index, document in enumerate(ordered, start=1):
        document_id = _require_str(document, "document_id")
        repeat_index = _require_int(document, "repeat_index")
        units = _require_int(document, "units")
        new_canonical_nodes = _require_int(document, "canonical_new_nodes_added")
        reused_canonical_nodes = _require_int(document, "canonical_reused_nodes")
        new_canonical_edges = _require_int(document, "canonical_new_edges_added")

        retrieval_cost = _retrieval_cost_for_document(
            document_id,
            units,
            doc_text_map,
            retrieval_tokens_per_unit=retrieval_tokens_per_unit,
        )
        substrate_cost = (
            new_node_cost * new_canonical_nodes
            + reused_node_cost * reused_canonical_nodes
            + new_edge_cost * new_canonical_edges
        )

        cumulative_retrieval_cost += retrieval_cost
        cumulative_substrate_cost += substrate_cost
        amortized_retrieval_cost = cumulative_retrieval_cost / step_index
        amortized_substrate_cost = cumulative_substrate_cost / step_index
        efficiency_ratio = (retrieval_cost / substrate_cost) if substrate_cost else 0.0
        cumulative_efficiency_ratio = (
            cumulative_retrieval_cost / cumulative_substrate_cost if cumulative_substrate_cost else 0.0
        )

        rows.append(
            {
                "step_index": step_index,
                "document_id": document_id,
                "repeat_index": repeat_index,
                "retrieval_cost": retrieval_cost,
                "substrate_cost": substrate_cost,
                "cumulative_retrieval_cost": cumulative_retrieval_cost,
                "cumulative_substrate_cost": cumulative_substrate_cost,
                "amortized_retrieval_cost": amortized_retrieval_cost,
                "amortized_substrate_cost": amortized_substrate_cost,
                "efficiency_ratio": efficiency_ratio,
                "cumulative_efficiency_ratio": cumulative_efficiency_ratio,
                "new_canonical_nodes": new_canonical_nodes,
                "reused_canonical_nodes": reused_canonical_nodes,
                "new_canonical_edges": new_canonical_edges,
                "new_node_cost_component": new_node_cost * new_canonical_nodes,
                "reused_node_cost_component": reused_node_cost * reused_canonical_nodes,
                "new_edge_cost_component": new_edge_cost * new_canonical_edges,
            }
        )
    return rows


def _build_document_text_map(summary: dict[str, object]) -> dict[str, str]:
    """Load controlled-corpus raw document text when the dataset root is available."""
    dataset_root_value = summary.get("dataset_root")
    if not dataset_root_value:
        return {}
    dataset_root = Path(str(dataset_root_value))
    if not dataset_root.is_absolute():
        dataset_root = PROJECT_ROOT / dataset_root
    if not dataset_root.exists():
        return {}

    text_map: dict[str, str] = {}
    for path in dataset_root.rglob("*.txt"):
        text_map[path.stem] = path.read_text(encoding="utf-8")
    return text_map


def _retrieval_cost_for_document(
    document_id: str,
    units: int,
    doc_text_map: dict[str, str],
    *,
    retrieval_tokens_per_unit: int,
) -> int:
    """Estimate retrieval cost using raw document text when available."""
    text = doc_text_map.get(document_id)
    if text is not None:
        return max(1, _estimate_tokens(text))
    return units * retrieval_tokens_per_unit


def _estimate_tokens(text: str) -> int:
    """Estimate token count using a simple chars/4 heuristic."""
    return max(1, round(len(text) / 4))


def _write_csv(path: Path, rows: list[dict[str, int | float | str]]) -> Path:
    """Write the efficiency comparison CSV."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "step_index",
                "document_id",
                "repeat_index",
                "retrieval_cost",
                "substrate_cost",
                "cumulative_retrieval_cost",
                "cumulative_substrate_cost",
                "amortized_retrieval_cost",
                "amortized_substrate_cost",
                "efficiency_ratio",
                "cumulative_efficiency_ratio",
                "new_canonical_nodes",
                "reused_canonical_nodes",
                "new_canonical_edges",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "step_index": row["step_index"],
                    "document_id": row["document_id"],
                    "repeat_index": row["repeat_index"],
                    "retrieval_cost": row["retrieval_cost"],
                    "substrate_cost": row["substrate_cost"],
                    "cumulative_retrieval_cost": row["cumulative_retrieval_cost"],
                    "cumulative_substrate_cost": row["cumulative_substrate_cost"],
                    "amortized_retrieval_cost": f"{float(row['amortized_retrieval_cost']):.3f}",
                    "amortized_substrate_cost": f"{float(row['amortized_substrate_cost']):.3f}",
                    "efficiency_ratio": f"{float(row['efficiency_ratio']):.3f}",
                    "cumulative_efficiency_ratio": f"{float(row['cumulative_efficiency_ratio']):.3f}",
                    "new_canonical_nodes": row["new_canonical_nodes"],
                    "reused_canonical_nodes": row["reused_canonical_nodes"],
                    "new_canonical_edges": row["new_canonical_edges"],
                }
            )
    return path


def _plot_amortized_cost_over_time(path: Path, rows: list[dict[str, int | float | str]]) -> Path:
    """Plot amortized retrieval and substrate costs over time."""
    x_values = [int(row["step_index"]) for row in rows]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_series(axis, x_values, [float(row["amortized_retrieval_cost"]) for row in rows], label="Retrieval", marker="o", linestyle="-")
    _plot_series(axis, x_values, [float(row["amortized_substrate_cost"]) for row in rows], label="Substrate", marker="s", linestyle="--")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Amortized Cost", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axis, loc="upper left")
    _style_axis(axis, rows)
    figure.tight_layout()
    figure.savefig(path, format="pdf")
    plt.close(figure)
    return path


def _plot_cumulative_efficiency_ratio(path: Path, rows: list[dict[str, int | float | str]]) -> Path:
    """Plot cumulative retrieval/substrate efficiency ratio over time."""
    x_values = [int(row["step_index"]) for row in rows]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    _plot_series(axis, x_values, [float(row["cumulative_efficiency_ratio"]) for row in rows], marker="o", linestyle="-")
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Cumulative Efficiency Ratio", fontsize=AXIS_LABEL_SIZE)
    _style_axis(axis, rows)
    figure.tight_layout()
    figure.savefig(path, format="pdf")
    plt.close(figure)
    return path


def _plot_substrate_cost_components(path: Path, rows: list[dict[str, int | float | str]]) -> Path:
    """Plot per-step substrate cost components as stacked bars."""
    x_values = [int(row["step_index"]) for row in rows]
    new_node_values = [float(row["new_node_cost_component"]) for row in rows]
    reused_node_values = [float(row["reused_node_cost_component"]) for row in rows]
    edge_values = [float(row["new_edge_cost_component"]) for row in rows]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.bar(x_values, new_node_values, label="New Nodes", hatch="//", edgecolor="black", linewidth=0.8)
    axis.bar(
        x_values,
        reused_node_values,
        bottom=new_node_values,
        label="Reused Nodes",
        hatch="\\\\",
        edgecolor="black",
        linewidth=0.8,
    )
    axis.bar(
        x_values,
        edge_values,
        bottom=[a + b for a, b in zip(new_node_values, reused_node_values, strict=True)],
        label="Edges",
        hatch="..",
        edgecolor="black",
        linewidth=0.8,
    )
    axis.set_xlabel("Processing Step", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Substrate Cost", fontsize=AXIS_LABEL_SIZE)
    _place_legend(axis, loc="upper left")
    _style_axis(axis, rows)
    figure.tight_layout()
    figure.savefig(path, format="pdf")
    plt.close(figure)
    return path


def _plot_series(axis: plt.Axes, x_values: list[int], y_values: list[float], *, label: str | None = None, marker: str = "o", linestyle: str = "-") -> None:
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


def _style_axis(axis: plt.Axes, rows: list[dict[str, int | float | str]]) -> None:
    """Apply consistent paper-style axis formatting."""
    axis.grid(True, linestyle="--", linewidth=0.5, alpha=GRID_ALPHA)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    axis.set_axisbelow(True)
    axis.set_xticks(_sparse_ticks(len(rows)))
    boundary = _repeat_boundary(rows)
    if boundary is not None:
        axis.axvline(boundary, color=REPEAT_BOUNDARY_COLOR, linestyle="--", linewidth=REPEAT_BOUNDARY_WIDTH)


def _sparse_ticks(count: int) -> list[int]:
    """Return sparse step ticks, always including the final step."""
    if count <= 0:
        return []
    ticks = list(range(1, count + 1, 5))
    if ticks[-1] != count:
        ticks.append(count)
    return ticks


def _repeat_boundary(rows: list[dict[str, int | float | str]]) -> float | None:
    """Return the x position where repeat 1 transitions to repeat 2."""
    for index in range(1, len(rows)):
        if int(rows[index - 1]["repeat_index"]) != int(rows[index]["repeat_index"]):
            return int(rows[index]["step_index"]) - 0.5
    return None


def _place_legend(axis: plt.Axes, *, loc: str = "best") -> None:
    """Place a compact legend."""
    axis.legend(loc=loc, fontsize=LEGEND_SIZE, frameon=False)


def _require_int(payload: dict[str, object], key: str) -> int:
    """Require an integer-valued field from a document record."""
    value = payload.get(key)
    if value is None:
        raise SystemExit(f"Missing required summary field: {key}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"Summary field {key} is not an integer: {value!r}") from exc


def _require_str(payload: dict[str, object], key: str) -> str:
    """Require a string-valued field from a document record."""
    value = payload.get(key)
    if value is None:
        raise SystemExit(f"Missing required summary field: {key}")
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
