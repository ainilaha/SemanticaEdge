"""Build publication-ready cross-model Table 1 from completed summaries.

Example:
python3 scripts/make_table1.py \
  --models qwen-max gpt-4o gpt-5.2 \
  --output-root outputs \
  --output-dir outputs/figures/main
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

CONDITIONS = ["canonical_full", "canonical_weak", "append_only"]
CONDITION_LABELS = {
    "canonical_full": "Full",
    "canonical_weak": "Weak",
    "append_only": "Append",
}
CSV_FILENAME = "table1_cross_model_summary.csv"
TEX_FILENAME = "table1_cross_model_summary.tex"
CAPTION = (
    "Cross-model summary of semantic substrate construction under full canonicalization, "
    "weak canonicalization, and append-only accumulation. Node reduction is computed "
    "relative to the append-only baseline for each model."
)


@dataclass(frozen=True)
class SummaryBundle:
    """Loaded summary for one model and condition."""

    model: str
    condition: str
    path: Path
    payload: dict[str, object]


@dataclass(frozen=True)
class TableRow:
    """One publication-facing Table 1 row."""

    model: str
    condition: str
    final_nodes: int
    final_edges: int
    reused_nodes: int
    new_nodes: int
    reuse_ratio: float
    node_reduction_vs_append_only: int
    failed_records: int


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for Table 1 generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["qwen-max", "gpt-4o", "gpt-5.2"])
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures/main"))
    parser.add_argument(
        "--allow-failed-records",
        action="store_true",
        help=(
            "Allow partial summaries by carrying forward the last valid cumulative totals. "
            "Default mode fails on any failed document record."
        ),
    )
    return parser


def main() -> int:
    """Load summaries, validate comparability, and write Table 1 outputs."""
    args = build_parser().parse_args()
    bundles = _load_bundles(args.models, args.output_root)
    _validate_all_bundles(bundles, allow_failed_records=args.allow_failed_records)
    rows = _build_rows(args.models, bundles)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / CSV_FILENAME
    tex_path = args.output_dir / TEX_FILENAME
    _write_csv(rows, csv_path)
    _write_latex(rows, tex_path)

    print(f"csv_output: {csv_path}")
    print(f"tex_output: {tex_path}")
    print(f"rows_written: {len(rows)}")
    failed_total = sum(row.failed_records for row in rows)
    if failed_total:
        print(f"warning: table includes partial summaries with {failed_total} failed records across rows")
    return 0


def _load_bundles(models: list[str], output_root: Path) -> dict[tuple[str, str], SummaryBundle]:
    """Load all requested model/condition summaries and fail if any are missing."""
    bundles: dict[tuple[str, str], SummaryBundle] = {}
    missing: list[Path] = []
    for model in models:
        for condition in CONDITIONS:
            path = output_root / model / condition / "summary.json"
            if not path.exists():
                missing.append(path)
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            bundles[(model, condition)] = SummaryBundle(
                model=model,
                condition=condition,
                path=path,
                payload=payload,
            )
    if missing:
        raise SystemExit("Missing required summary files:\n" + "\n".join(str(path) for path in missing))
    return bundles


def _validate_all_bundles(
    bundles: dict[tuple[str, str], SummaryBundle],
    *,
    allow_failed_records: bool,
) -> None:
    """Validate per-summary success and per-model condition alignment."""
    for bundle in bundles.values():
        failures = _failed_records(bundle.payload)
        if failures and not allow_failed_records:
            sample = "; ".join(f"#{index} {doc_id}: {error}" for index, doc_id, error in failures[:5])
            raise SystemExit(f"Summary contains failed records: {bundle.path}\n{sample}")
        if failures:
            print(f"warning: allowing {len(failures)} failed records in {bundle.path}")
        if bundle.condition == "append_only":
            reused = _require_int(_require_dict(bundle.payload, "batch_totals"), "total_reused_nodes")
            if reused != 0:
                raise SystemExit(f"Append-only reused nodes must be zero in {bundle.path}; found {reused}")

    models = sorted({model for model, _condition in bundles})
    for model in models:
        model_bundles = [bundles[(model, condition)] for condition in CONDITIONS]
        _validate_model_alignment(model, model_bundles)


def _failed_records(summary: dict[str, object]) -> list[tuple[int, str, str]]:
    """Return failed records in a summary."""
    documents = _documents(summary)
    return [
        (index, str(document.get("document_id", "")), str(document.get("error")))
        for index, document in enumerate(documents, start=1)
        if document.get("error")
    ]


def _validate_model_alignment(model: str, bundles: list[SummaryBundle]) -> None:
    """Confirm one model's three condition summaries are comparable."""
    datasets = {str(bundle.payload.get("dataset")) for bundle in bundles}
    if len(datasets) != 1:
        raise SystemExit(f"Dataset mismatch for {model}: {sorted(datasets)}")

    repeats = {int(bundle.payload.get("repeat") or 0) for bundle in bundles}
    if len(repeats) != 1:
        raise SystemExit(f"Repeat mismatch for {model}: {sorted(repeats)}")

    document_counts = {int(bundle.payload.get("document_count") or 0) for bundle in bundles}
    if len(document_counts) != 1:
        raise SystemExit(f"Document-count mismatch for {model}: {sorted(document_counts)}")

    reference_keys: list[tuple[int, str]] | None = None
    for bundle in bundles:
        keys = [(int(document.get("repeat_index", 0) or 0), str(document.get("document_id", ""))) for document in _documents(bundle.payload)]
        if reference_keys is None:
            reference_keys = keys
        elif keys != reference_keys:
            raise SystemExit(f"Document order mismatch for {model}: {bundle.path}")


def _build_rows(models: list[str], bundles: dict[tuple[str, str], SummaryBundle]) -> list[TableRow]:
    """Build rows in the requested model and condition order."""
    rows: list[TableRow] = []
    for model in models:
        append_final_nodes = _append_final_nodes(bundles[(model, "append_only")].payload)
        for condition in CONDITIONS:
            bundle = bundles[(model, condition)]
            if condition == "append_only":
                rows.append(_append_row(model, bundle.payload))
            else:
                rows.append(_canonical_row(model, condition, bundle.payload, append_final_nodes))
    return rows


def _canonical_row(model: str, condition: str, summary: dict[str, object], append_final_nodes: int) -> TableRow:
    """Build a canonical condition row."""
    batch_totals = _require_dict(summary, "batch_totals")
    final_record = _last_document_with_field(summary, "canonical_total_nodes")
    reused_nodes = _require_int(batch_totals, "total_canonical_reused_nodes")
    new_nodes = _require_int(batch_totals, "total_canonical_new_nodes")
    denominator = reused_nodes + new_nodes
    if denominator <= 0:
        raise SystemExit(f"Invalid zero node total for {model}/{condition}")
    final_nodes = _require_int(final_record, "canonical_total_nodes")
    return TableRow(
        model=model,
        condition=CONDITION_LABELS[condition],
        final_nodes=final_nodes,
        final_edges=_require_int(final_record, "canonical_total_edges"),
        reused_nodes=reused_nodes,
        new_nodes=new_nodes,
        reuse_ratio=reused_nodes / denominator,
        node_reduction_vs_append_only=append_final_nodes - final_nodes,
        failed_records=len(_failed_records(summary)),
    )


def _append_row(model: str, summary: dict[str, object]) -> TableRow:
    """Build an append-only baseline row."""
    batch_totals = _require_dict(summary, "batch_totals")
    final_record = _last_document_with_field(summary, "append_only_total_nodes")
    reused_nodes = _require_int(batch_totals, "total_reused_nodes")
    if reused_nodes != 0:
        raise SystemExit(f"Append-only reused nodes must be zero for {model}; found {reused_nodes}")
    return TableRow(
        model=model,
        condition=CONDITION_LABELS["append_only"],
        final_nodes=_append_final_nodes(summary),
        final_edges=_require_int(final_record, "append_only_total_edges"),
        reused_nodes=0,
        new_nodes=_require_int(batch_totals, "total_new_nodes"),
        reuse_ratio=0.0,
        node_reduction_vs_append_only=0,
        failed_records=len(_failed_records(summary)),
    )


def _append_final_nodes(summary: dict[str, object]) -> int:
    """Return append-only final nodes using the final cumulative total."""
    return _require_int(_last_document_with_field(summary, "append_only_total_nodes"), "append_only_total_nodes")


def _last_document_with_field(summary: dict[str, object], field: str) -> dict[str, object]:
    """Return the final document record with a non-null cumulative field."""
    documents = _documents(summary)
    for document in reversed(documents):
        if document.get(field) is not None:
            return document
    raise SystemExit(f"Summary has no successful document records with field: {field}")


def _documents(summary: dict[str, object]) -> list[dict[str, object]]:
    """Return validated document records."""
    documents = summary.get("documents")
    if not isinstance(documents, list) or not documents:
        raise SystemExit("Summary has no document records")
    if not all(isinstance(document, dict) for document in documents):
        raise SystemExit("Summary documents must all be objects")
    return documents  # type: ignore[return-value]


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
    """Write Table 1 rows to CSV."""
    fieldnames = [
        "Model",
        "Condition",
        "Final Nodes",
        "Final Edges",
        "Reused Nodes",
        "New Nodes",
        "Reuse Ratio (%)",
        "Node Reduction vs Append-only",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "Model": row.model,
                    "Condition": row.condition,
                    "Final Nodes": row.final_nodes,
                    "Final Edges": row.final_edges,
                    "Reused Nodes": row.reused_nodes,
                    "New Nodes": row.new_nodes,
                    "Reuse Ratio (%)": f"{row.reuse_ratio * 100.0:.1f}",
                    "Node Reduction vs Append-only": row.node_reduction_vs_append_only,
                }
            )


def _write_latex(rows: list[TableRow], path: Path) -> None:
    """Write a booktabs LaTeX table for direct paper insertion."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{CAPTION}}}",
        r"\label{tab:cross_model_summary}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        "Model & Condition & Final Nodes & Final Edges & Reused Nodes & New Nodes & Reuse Ratio (\\%) & Node Reduction vs Append-only \\\\",
        r"\midrule",
    ]
    previous_model: str | None = None
    for row in rows:
        if previous_model is not None and row.model != previous_model:
            lines.append(r"\addlinespace")
        previous_model = row.model
        lines.append(
            f"{_latex_escape(row.model)} & {_latex_escape(row.condition)} & {row.final_nodes} & {row.final_edges} & {row.reused_nodes} & {row.new_nodes} & {row.reuse_ratio * 100.0:.1f} & {row.node_reduction_vs_append_only} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _latex_escape(value: str) -> str:
    """Escape minimal LaTeX-sensitive characters in table strings."""
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
    }
    for source, target in replacements.items():
        value = value.replace(source, target)
    return value


if __name__ == "__main__":
    raise SystemExit(main())
