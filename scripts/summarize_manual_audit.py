"""Summarize annotated manual audit results into CSV and LaTeX tables."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

REVIEW_PATH = Path("outputs/figures/main/manual_audit_review.csv")
CSV_OUTPUT = Path("outputs/figures/main/manual_audit_summary.csv")
TEX_OUTPUT = Path("outputs/figures/main/manual_audit_summary.tex")
GROUP_ORDER = ["overall", "paraphrase", "boundary", "mixed_update"]


@dataclass(slots=True)
class AuditCounts:
    """Binary merge-decision confusion counts for one slice of the audit."""

    total_rows: int = 0
    correct_merge: int = 0
    false_split: int = 0
    false_merge: int = 0
    correct_do_not_merge: int = 0


def main() -> int:
    """Load the annotated review CSV and write audit summary tables."""
    rows = _load_review_rows(REVIEW_PATH)
    grouped = {group: AuditCounts() for group in GROUP_ORDER}

    for row in rows:
        group = row["group"]
        if group not in grouped:
            grouped[group] = AuditCounts()
        _accumulate(grouped["overall"], row)
        _accumulate(grouped[group], row)

    summary_rows = [_summary_row(group, grouped[group]) for group in GROUP_ORDER if grouped[group].total_rows > 0]
    CSV_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(CSV_OUTPUT, summary_rows)
    _write_latex(TEX_OUTPUT, summary_rows)

    print("manual audit summary:")
    for row in summary_rows:
        print(row)
    print(f"csv_output: {CSV_OUTPUT}")
    print(f"tex_output: {TEX_OUTPUT}")
    return 0


def _load_review_rows(path: Path) -> list[dict[str, str]]:
    """Load the annotated review CSV and require completed judgments."""
    if not path.exists():
        raise SystemExit(f"Missing manual audit review file: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit("Manual audit review file has no rows")

    missing = [row["pair_id"] for row in rows if not row.get("judgment", "").strip()]
    if missing:
        preview = ", ".join(missing[:5])
        raise SystemExit(f"Manual audit review has blank judgments for {len(missing)} rows: {preview}")
    return rows


def _accumulate(counts: AuditCounts, row: dict[str, str]) -> None:
    """Accumulate one annotated row into audit counts."""
    human_merge = _parse_human_merge(row["judgment"])
    system_merge = _parse_system_merge(row["system_outcome"])
    counts.total_rows += 1
    if human_merge and system_merge:
        counts.correct_merge += 1
    elif human_merge and not system_merge:
        counts.false_split += 1
    elif not human_merge and system_merge:
        counts.false_merge += 1
    else:
        counts.correct_do_not_merge += 1


def _parse_human_merge(value: str) -> bool:
    """Parse the human judgment into a binary merge / do_not_merge target."""
    normalized = value.strip().lower()
    merge_labels = {"merge", "correct_merge", "yes", "same", "merged"}
    do_not_merge_labels = {"do_not_merge", "dont_merge", "split", "different", "no", "false_merge", "false_split", "correct_do_not_merge"}
    if normalized in merge_labels:
        return True
    if normalized in do_not_merge_labels:
        return False
    raise SystemExit(
        "Unsupported judgment value "
        f"{value!r}. Use one of merge / do_not_merge (or supported aliases)."
    )


def _parse_system_merge(value: str) -> bool:
    """Parse the recorded system outcome into a binary merge decision."""
    normalized = value.strip().lower()
    if normalized == "merge":
        return True
    if normalized == "do_not_merge":
        return False
    raise SystemExit(f"Unsupported system_outcome value: {value!r}")


def _summary_row(group: str, counts: AuditCounts) -> dict[str, object]:
    """Convert counts into one summary row with derived metrics."""
    merge_precision = _safe_ratio(counts.correct_merge, counts.correct_merge + counts.false_merge)
    merge_recall = _safe_ratio(counts.correct_merge, counts.correct_merge + counts.false_split)
    false_merge_rate = _safe_ratio(counts.false_merge, counts.false_merge + counts.correct_do_not_merge)
    return {
        "group": group,
        "audited_pairs": counts.total_rows,
        "correct_merge": counts.correct_merge,
        "false_split": counts.false_split,
        "false_merge": counts.false_merge,
        "merge_precision": f"{merge_precision:.3f}",
        "merge_recall": f"{merge_recall:.3f}",
        "false_merge_rate": f"{false_merge_rate:.3f}",
    }


def _safe_ratio(numerator: int, denominator: int) -> float:
    """Compute a safe ratio with zero-denominator handling."""
    return numerator / denominator if denominator else 0.0


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write the audit summary CSV."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "group",
                "audited_pairs",
                "correct_merge",
                "false_split",
                "false_merge",
                "merge_precision",
                "merge_recall",
                "false_merge_rate",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_latex(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a compact LaTeX summary table."""
    lines = [
        "\\begin{tabular}{lrrrrrrr}",
        "\\hline",
        "Group & Audited Pairs & Correct Merge & False Split & False Merge & Merge Precision & Merge Recall & False-merge Rate \\\\",
        "\\hline",
    ]
    for row in rows:
        lines.append(
            f"{_latex_escape(_display_group(row['group']))} & {row['audited_pairs']} & {row['correct_merge']} & {row['false_split']} & {row['false_merge']} & {row['merge_precision']} & {row['merge_recall']} & {row['false_merge_rate']} \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _display_group(value: str) -> str:
    """Convert internal group ids to paper-facing display labels."""
    mapping = {
        "overall": "Overall",
        "paraphrase": "Paraphrase",
        "boundary": "Boundary",
        "mixed_update": "Mixed / Update",
    }
    return mapping.get(value, value)


def _latex_escape(value: str) -> str:
    """Escape minimal LaTeX-sensitive characters."""
    return value.replace("&", r"\\&").replace("%", r"\\%").replace("_", r"\\_")


if __name__ == "__main__":
    raise SystemExit(main())
