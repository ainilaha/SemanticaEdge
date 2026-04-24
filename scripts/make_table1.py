"""Build Table 1 from the completed Qwen experiment summaries.

Outputs:
- outputs/figures/main/table1_experiment_summary.csv
- outputs/figures/main/table1_experiment_summary.tex
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

FULL_SUMMARY = Path("outputs/qwen-max/canonical_full/summary.json")
WEAK_SUMMARY = Path("outputs/qwen-max/canonical_weak/summary.json")
APPEND_SUMMARY = Path("outputs/qwen-max/append_only/summary.json")
OUTPUT_DIR = Path("outputs/figures/main")
CSV_OUTPUT = OUTPUT_DIR / "table1_experiment_summary.csv"
TEX_OUTPUT = OUTPUT_DIR / "table1_experiment_summary.tex"


@dataclass(slots=True)
class TableRow:
    """One Table 1 row with the paper-facing summary metrics."""

    condition: str
    final_nodes: int
    final_edges: int
    total_reused_nodes: int
    total_new_nodes: int
    reuse_ratio: float
    node_savings_vs_append_only: int


def main() -> int:
    """Load the three summaries, validate them, and write Table 1 outputs."""
    full_summary = _load_summary(FULL_SUMMARY)
    weak_summary = _load_summary(WEAK_SUMMARY)
    append_summary = _load_summary(APPEND_SUMMARY)

    _validate_alignment(full_summary, weak_summary, append_summary)

    append_final_nodes = _append_final_nodes(append_summary)

    rows = [
        _canonical_row("Full canonical", full_summary, append_final_nodes),
        _canonical_row("Weak canonical", weak_summary, append_final_nodes),
        _append_row("Append-only", append_summary),
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(rows, CSV_OUTPUT)
    _write_latex(rows, TEX_OUTPUT)

    print("Table 1 values:")
    for row in rows:
        print(
            f"- {row.condition}: Final Nodes={row.final_nodes}, Final Edges={row.final_edges}, "
            f"Total Reused Nodes={row.total_reused_nodes}, Total New Nodes={row.total_new_nodes}, "
            f"Reuse Ratio={row.reuse_ratio:.3f}, Node Savings vs Append-only={row.node_savings_vs_append_only}"
        )
    print(f"csv_output: {CSV_OUTPUT}")
    print(f"tex_output: {TEX_OUTPUT}")
    return 0


def _load_summary(path: Path) -> dict[str, object]:
    """Load one summary JSON file with an explicit missing-file error."""
    if not path.exists():
        raise SystemExit(f"Missing summary file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_alignment(
    full_summary: dict[str, object],
    weak_summary: dict[str, object],
    append_summary: dict[str, object],
) -> None:
    """Validate that the three summaries are directly comparable."""
    dataset_values = {
        str(full_summary.get("dataset")),
        str(weak_summary.get("dataset")),
        str(append_summary.get("dataset")),
    }
    if len(dataset_values) != 1:
        raise SystemExit(f"Dataset mismatch across summaries: {sorted(dataset_values)}")

    repeat_values = {
        int(full_summary.get("repeat") or 0),
        int(weak_summary.get("repeat") or 0),
        int(append_summary.get("repeat") or 0),
    }
    if len(repeat_values) != 1:
        raise SystemExit(f"Repeat-count mismatch across summaries: {sorted(repeat_values)}")

    document_count_values = {
        int(full_summary.get("document_count") or 0),
        int(weak_summary.get("document_count") or 0),
        int(append_summary.get("document_count") or 0),
    }
    if len(document_count_values) != 1:
        raise SystemExit(f"Document-count mismatch across summaries: {sorted(document_count_values)}")


def _canonical_row(condition: str, summary: dict[str, object], append_final_nodes: int) -> TableRow:
    """Build the full/weak canonical row with strict field validation."""
    batch_totals = _require_dict(summary, "batch_totals")
    final_record = _last_document(summary)

    final_nodes = _require_int(final_record, "canonical_total_nodes")
    final_edges = _require_int(final_record, "canonical_total_edges")
    total_reused_nodes = _require_int(batch_totals, "total_canonical_reused_nodes")
    total_new_nodes = _require_int(batch_totals, "total_canonical_new_nodes")
    denominator = total_reused_nodes + total_new_nodes
    if denominator <= 0:
        raise SystemExit(f"Invalid canonical totals for {condition}: reused + new must be > 0")

    return TableRow(
        condition=condition,
        final_nodes=final_nodes,
        final_edges=final_edges,
        total_reused_nodes=total_reused_nodes,
        total_new_nodes=total_new_nodes,
        reuse_ratio=total_reused_nodes / denominator,
        node_savings_vs_append_only=append_final_nodes - final_nodes,
    )


def _append_row(condition: str, summary: dict[str, object]) -> TableRow:
    """Build the append-only baseline row."""
    batch_totals = _require_dict(summary, "batch_totals")
    final_record = _last_document(summary)

    final_nodes = _append_final_nodes(summary)
    final_edges = _require_int(final_record, "append_only_total_edges")
    total_new_nodes = _require_int(batch_totals, "total_new_nodes")

    return TableRow(
        condition=condition,
        final_nodes=final_nodes,
        final_edges=final_edges,
        total_reused_nodes=0,
        total_new_nodes=total_new_nodes,
        reuse_ratio=0.0,
        node_savings_vs_append_only=0,
    )


def _append_final_nodes(summary: dict[str, object]) -> int:
    """Return the stable append-only final node count, falling back if necessary."""
    final_record = _last_document(summary)
    value = final_record.get("append_only_total_nodes")
    if value is not None:
        return _require_int(final_record, "append_only_total_nodes")
    batch_totals = _require_dict(summary, "batch_totals")
    return _require_int(batch_totals, "total_new_nodes")


def _last_document(summary: dict[str, object]) -> dict[str, object]:
    """Return the final aligned document record."""
    documents = summary.get("documents")
    if not isinstance(documents, list) or not documents:
        raise SystemExit("Summary has no document records")
    ordered = sorted(
        (document for document in documents if isinstance(document, dict)),
        key=lambda document: (
            int(document.get("repeat_index", 0) or 0),
            str(document.get("document_id", "")),
        ),
    )
    if not ordered:
        raise SystemExit("Summary has no valid document objects")
    return ordered[-1]


def _require_dict(payload: dict[str, object], key: str) -> dict[str, object]:
    """Require a nested object field."""
    value = payload.get(key)
    if not isinstance(value, dict):
        raise SystemExit(f"Missing or invalid object field: {key}")
    return value


def _require_int(payload: dict[str, object], key: str) -> int:
    """Require an integer-like field."""
    value = payload.get(key)
    if value is None:
        raise SystemExit(f"Missing expected field: {key}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"Field {key} is not an integer: {value!r}") from exc


def _write_csv(rows: list[TableRow], path: Path) -> None:
    """Write the table rows to CSV."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "Condition",
                "Final Nodes",
                "Final Edges",
                "Total Reused Nodes",
                "Total New Nodes",
                "Reuse Ratio",
                "Node Savings vs Append-only",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "Condition": row.condition,
                    "Final Nodes": row.final_nodes,
                    "Final Edges": row.final_edges,
                    "Total Reused Nodes": row.total_reused_nodes,
                    "Total New Nodes": row.total_new_nodes,
                    "Reuse Ratio": f"{row.reuse_ratio:.3f}",
                    "Node Savings vs Append-only": row.node_savings_vs_append_only,
                }
            )


def _write_latex(rows: list[TableRow], path: Path) -> None:
    """Write a compact LaTeX table for direct paper insertion."""
    lines = [
        "\\begin{tabular}{lrrrrrr}",
        "\\hline",
        "Condition & Final Nodes & Final Edges & Total Reused Nodes & Total New Nodes & Reuse Ratio & Node Savings vs Append-only \\\\",
        "\\hline",
    ]
    for row in rows:
        lines.append(
            f"{_latex_escape(row.condition)} & {row.final_nodes} & {row.final_edges} & {row.total_reused_nodes} & {row.total_new_nodes} & {row.reuse_ratio:.3f} & {row.node_savings_vs_append_only} \\\\"
        )
    lines.extend([
        "\\hline",
        "\\end{tabular}",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def _latex_escape(value: str) -> str:
    """Escape minimal LaTeX-sensitive characters in table strings."""
    replacements = {
        "&": r"\\&",
        "%": r"\\%",
        "_": r"\\_",
    }
    for source, target in replacements.items():
        value = value.replace(source, target)
    return value


if __name__ == "__main__":
    raise SystemExit(main())
