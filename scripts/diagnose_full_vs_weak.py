"""Diagnose canonical_full vs canonical_weak summary differences.

Example:
python3 scripts/diagnose_full_vs_weak.py \
  --full-summary outputs/qwen-max/canonical_full/summary.json \
  --weak-summary outputs/qwen-max/canonical_weak/summary.json \
  --output outputs/figures/main/full_vs_weak_diagnosis.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


GROUP_LABELS = {
    "a": "core",
    "b": "paraphrase",
    "c": "updates",
    "d": "boundary",
}


def build_parser() -> argparse.ArgumentParser:
    """Build the diagnostic CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-summary", type=Path, default=Path("outputs/qwen-max/canonical_full/summary.json"))
    parser.add_argument("--weak-summary", type=Path, default=Path("outputs/qwen-max/canonical_weak/summary.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/figures/main/full_vs_weak_diagnosis.csv"))
    return parser


def main() -> int:
    """Compare full and weak canonicalization summaries and write diagnostics."""
    args = build_parser().parse_args()
    full_summary = _load_summary(args.full_summary)
    weak_summary = _load_summary(args.weak_summary)
    full_docs = _documents(full_summary, args.full_summary)
    weak_docs = _documents(weak_summary, args.weak_summary)
    _validate_alignment(full_summary, weak_summary, full_docs, weak_docs)

    rows = [_build_row(index, full_doc, weak_doc) for index, (full_doc, weak_doc) in enumerate(zip(full_docs, weak_docs, strict=True), start=1)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output, rows)
    summary_path = args.output.with_name("full_vs_weak_diagnosis_summary.txt")
    summary_text = _build_summary(rows, args.full_summary, args.weak_summary)
    summary_path.write_text(summary_text, encoding="utf-8")

    print(f"csv_output: {args.output}")
    print(f"summary_output: {summary_path}")
    print("top_weak_outperforms_full:")
    for row in _top_weak_outperforms_full(rows)[:10]:
        print(
            f"step={row['step_index']} repeat={row['repeat_index']} document_id={row['document_id']} "
            f"delta_total_nodes={row['delta_total_nodes']} delta_reused_nodes={row['delta_reused_nodes']} "
            f"delta_new_nodes={row['delta_new_nodes']}"
        )
    return 0


def _load_summary(path: Path) -> dict[str, object]:
    """Load a summary JSON file."""
    if not path.exists():
        raise SystemExit(f"Missing summary file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _documents(summary: dict[str, object], path: Path) -> list[dict[str, object]]:
    """Return validated document records."""
    docs = summary.get("documents")
    if not isinstance(docs, list) or not docs:
        raise SystemExit(f"Summary has no document records: {path}")
    if not all(isinstance(doc, dict) for doc in docs):
        raise SystemExit(f"Summary documents must be objects: {path}")
    return docs  # type: ignore[return-value]


def _validate_alignment(
    full_summary: dict[str, object],
    weak_summary: dict[str, object],
    full_docs: list[dict[str, object]],
    weak_docs: list[dict[str, object]],
) -> None:
    """Validate repeat count, document IDs, and processing order."""
    full_repeat = int(full_summary.get("repeat") or 0)
    weak_repeat = int(weak_summary.get("repeat") or 0)
    if full_repeat != weak_repeat:
        raise SystemExit(f"Repeat mismatch: full={full_repeat}, weak={weak_repeat}")
    if len(full_docs) != len(weak_docs):
        raise SystemExit(f"Document count mismatch: full={len(full_docs)}, weak={len(weak_docs)}")

    full_keys = [_key(doc) for doc in full_docs]
    weak_keys = [_key(doc) for doc in weak_docs]
    if full_keys != weak_keys:
        mismatch_index = next((index for index, (left, right) in enumerate(zip(full_keys, weak_keys), start=1) if left != right), None)
        raise SystemExit(
            f"Processing order mismatch at step {mismatch_index}: "
            f"full={full_keys[mismatch_index - 1] if mismatch_index else None}, "
            f"weak={weak_keys[mismatch_index - 1] if mismatch_index else None}"
        )

    if set(full_keys) != set(weak_keys):
        raise SystemExit("Document ID sets do not match between full and weak summaries")


def _key(doc: dict[str, object]) -> tuple[int, str]:
    """Return the alignment key for one document record."""
    return int(doc.get("repeat_index") or 0), str(doc.get("document_id") or "")


def _build_row(step_index: int, full_doc: dict[str, object], weak_doc: dict[str, object]) -> dict[str, object]:
    """Build one aligned diagnostic row."""
    full_new = _int_or_zero(full_doc.get("canonical_new_nodes_added"))
    weak_new = _int_or_zero(weak_doc.get("canonical_new_nodes_added"))
    full_reused = _int_or_zero(full_doc.get("canonical_reused_nodes"))
    weak_reused = _int_or_zero(weak_doc.get("canonical_reused_nodes"))
    full_total = _int_or_zero(full_doc.get("canonical_total_nodes"))
    weak_total = _int_or_zero(weak_doc.get("canonical_total_nodes"))
    return {
        "step_index": step_index,
        "repeat_index": int(full_doc.get("repeat_index") or 0),
        "document_id": str(full_doc.get("document_id") or ""),
        "group": _infer_group(str(full_doc.get("document_id") or "")),
        "full_new_nodes": full_new,
        "weak_new_nodes": weak_new,
        "full_reused_nodes": full_reused,
        "weak_reused_nodes": weak_reused,
        "full_total_nodes": full_total,
        "weak_total_nodes": weak_total,
        "full_new_edges": _int_or_zero(full_doc.get("canonical_new_edges_added")),
        "weak_new_edges": _int_or_zero(weak_doc.get("canonical_new_edges_added")),
        "full_units": _int_or_zero(full_doc.get("units")),
        "weak_units": _int_or_zero(weak_doc.get("units")),
        "full_links": _int_or_zero(full_doc.get("links")),
        "weak_links": _int_or_zero(weak_doc.get("links")),
        "delta_total_nodes": full_total - weak_total,
        "delta_reused_nodes": full_reused - weak_reused,
        "delta_new_nodes": full_new - weak_new,
    }


def _infer_group(document_id: str) -> str:
    """Infer the controlled-corpus group from a document id prefix."""
    return GROUP_LABELS.get(document_id[:1].lower(), "unknown")


def _int_or_zero(value: object) -> int:
    """Convert an integer-like value, treating missing failed-record fields as zero."""
    if value is None:
        return 0
    return int(value)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write row-level diagnostics to CSV."""
    fieldnames = [
        "step_index",
        "repeat_index",
        "document_id",
        "group",
        "full_new_nodes",
        "weak_new_nodes",
        "full_reused_nodes",
        "weak_reused_nodes",
        "full_total_nodes",
        "weak_total_nodes",
        "full_new_edges",
        "weak_new_edges",
        "full_units",
        "weak_units",
        "full_links",
        "weak_links",
        "delta_total_nodes",
        "delta_reused_nodes",
        "delta_new_nodes",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_summary(rows: list[dict[str, object]], full_path: Path, weak_path: Path) -> str:
    """Build the text summary with top rows and group-level aggregates."""
    lines = [
        "Full vs Weak Canonicalization Diagnosis",
        "========================================",
        "",
        f"full_summary: {full_path}",
        f"weak_summary: {weak_path}",
        f"aligned_rows: {len(rows)}",
        "",
        "Top weak-outperforms-full rows",
        "-------------------------------",
    ]
    top_rows = _top_weak_outperforms_full(rows)[:10]
    if not top_rows:
        lines.append("none")
    else:
        for row in top_rows:
            lines.append(
                f"step {row['step_index']} | repeat {row['repeat_index']} | {row['document_id']} | "
                f"full_total={row['full_total_nodes']} weak_total={row['weak_total_nodes']} | "
                f"full_reused={row['full_reused_nodes']} weak_reused={row['weak_reused_nodes']} | "
                f"full_new={row['full_new_nodes']} weak_new={row['weak_new_nodes']}"
            )

    lines.extend(["", "Group summary", "-------------"])
    for group in ["core", "paraphrase", "updates", "boundary", "unknown"]:
        group_rows = [row for row in rows if row["group"] == group]
        if not group_rows:
            continue
        weak_lower_total = sum(1 for row in group_rows if int(row["weak_total_nodes"]) < int(row["full_total_nodes"]))
        weak_higher_reuse = sum(1 for row in group_rows if int(row["weak_reused_nodes"]) > int(row["full_reused_nodes"]))
        lines.append(
            f"{group}: rows={len(group_rows)}, "
            f"mean_delta_total_nodes={_mean_field(group_rows, 'delta_total_nodes'):.3f}, "
            f"mean_delta_reused_nodes={_mean_field(group_rows, 'delta_reused_nodes'):.3f}, "
            f"mean_delta_new_nodes={_mean_field(group_rows, 'delta_new_nodes'):.3f}, "
            f"weak_lower_total_count={weak_lower_total}, "
            f"weak_higher_reuse_count={weak_higher_reuse}"
        )
    return "\n".join(lines) + "\n"


def _top_weak_outperforms_full(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Return rows where weak has fewer total nodes or higher per-step reuse than full."""
    candidates = [
        row
        for row in rows
        if int(row["weak_total_nodes"]) < int(row["full_total_nodes"])
        or int(row["weak_reused_nodes"]) > int(row["full_reused_nodes"])
    ]
    return sorted(
        candidates,
        key=lambda row: (
            int(row["full_total_nodes"]) - int(row["weak_total_nodes"]),
            int(row["weak_reused_nodes"]) - int(row["full_reused_nodes"]),
        ),
        reverse=True,
    )


def _mean_field(rows: list[dict[str, object]], field: str) -> float:
    """Return a numeric mean for one field."""
    return mean(float(row[field]) for row in rows)


if __name__ == "__main__":
    raise SystemExit(main())
