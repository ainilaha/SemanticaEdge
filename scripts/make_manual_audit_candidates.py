"""Generate candidate unit pairs for manual merge-correctness audit."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

SUMMARY_PATH = Path("outputs/qwen-max/canonical_full/summary.json")
RUN_ROOT = Path("outputs/qwen-max/canonical_full")
CANDIDATES_PATH = Path("outputs/figures/main/manual_audit_candidates.csv")
TEMPLATE_PATH = Path("outputs/figures/main/manual_audit_template.csv")
REVIEW_PATH = Path("outputs/figures/main/manual_audit_review.csv")
STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "for",
    "with",
    "is",
    "are",
    "as",
    "by",
    "on",
    "that",
    "this",
    "from",
    "be",
    "when",
    "if",
    "than",
    "into",
    "at",
    "it",
    "its",
    "their",
    "can",
    "not",
    "vs",
}


@dataclass(slots=True)
class UnitRecord:
    """One extracted unit with its matched canonical node identifier."""

    doc_id: str
    group: str
    unit_id: str
    text: str
    canonical_node_id: str | None


@dataclass(slots=True)
class CandidatePair:
    """One manual-audit candidate pair."""

    pair_id: str
    group: str
    doc_a: str
    unit_a: str
    doc_b: str
    unit_b: str
    expected_label: str
    system_outcome: str
    judgment: str
    notes: str


def main() -> int:
    """Build and write the manual audit candidate sheets."""
    doc_ids = _load_doc_ids(SUMMARY_PATH)
    units_by_doc = _load_units(doc_ids)

    paraphrase_pairs = _select_paraphrase_pairs(units_by_doc)
    boundary_pairs = _select_boundary_pairs(units_by_doc)
    mixed_pairs = _select_mixed_pairs(units_by_doc)

    candidates = paraphrase_pairs + boundary_pairs + mixed_pairs
    if len(candidates) != 32:
        raise SystemExit(f"Expected 32 audit pairs, found {len(candidates)}")

    CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(CANDIDATES_PATH, candidates)
    _write_csv(TEMPLATE_PATH, _template_rows(candidates))
    _write_review_csv(REVIEW_PATH, candidates)

    print(f"wrote {len(paraphrase_pairs)} paraphrase candidates")
    print(f"wrote {len(boundary_pairs)} boundary candidates")
    print(f"wrote {len(mixed_pairs)} mixed/update candidates")
    print(f"manual_audit_candidates: {CANDIDATES_PATH}")
    print(f"manual_audit_template: {TEMPLATE_PATH}")
    print(f"manual_audit_review: {REVIEW_PATH}")
    return 0


def _load_doc_ids(path: Path) -> list[str]:
    """Load ordered document ids from the canonical-full summary."""
    if not path.exists():
        raise SystemExit(f"Missing summary file: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    documents = summary.get("documents")
    if not isinstance(documents, list) or not documents:
        raise SystemExit("Canonical-full summary has no document records")
    doc_ids = sorted({str(document.get("document_id", "")) for document in documents if isinstance(document, dict)})
    if not doc_ids:
        raise SystemExit("Canonical-full summary has no valid document ids")
    return doc_ids


def _load_units(doc_ids: list[str]) -> dict[str, list[UnitRecord]]:
    """Load per-document units and canonical-node mappings from run artifacts."""
    units_by_doc: dict[str, list[UnitRecord]] = {}
    for doc_id in doc_ids:
        doc_dir = RUN_ROOT / doc_id
        units_path = doc_dir / "units.json"
        merge_debug_path = doc_dir / "global_merge_debug.json"
        if not units_path.exists() or not merge_debug_path.exists():
            raise SystemExit(f"Missing required per-document artifact for {doc_id}")

        unit_payload = json.loads(units_path.read_text(encoding="utf-8"))
        merge_payload = json.loads(merge_debug_path.read_text(encoding="utf-8"))
        unit_rows = unit_payload.get("units")
        merge_rows = merge_payload.get("units")
        if not isinstance(unit_rows, list) or not isinstance(merge_rows, list):
            raise SystemExit(f"Invalid unit artifact structure for {doc_id}")

        node_by_text = {
            str(row.get("canonical_text", "")): row.get("matched_canonical_node_id")
            for row in merge_rows
            if isinstance(row, dict)
        }
        units_by_doc[doc_id] = [
            UnitRecord(
                doc_id=doc_id,
                group=doc_id[:1].lower(),
                unit_id=str(unit.get("unit_id", "")),
                text=str(unit.get("canonical_text", "")),
                canonical_node_id=(
                    None
                    if node_by_text.get(str(unit.get("canonical_text", ""))) is None
                    else str(node_by_text[str(unit.get("canonical_text", ""))])
                ),
            )
            for unit in unit_rows
            if isinstance(unit, dict)
        ]
    return units_by_doc


def _select_paraphrase_pairs(units_by_doc: dict[str, list[UnitRecord]]) -> list[CandidatePair]:
    """Select 12 paraphrase candidates expected to merge."""
    selected: list[tuple[float, UnitRecord, UnitRecord]] = []
    extras: list[tuple[float, UnitRecord, UnitRecord]] = []
    for index in range(1, 9):
        doc_a = _find_doc(units_by_doc, f"a{index:02d}_")
        doc_b = _find_doc(units_by_doc, f"b{index:02d}_")
        matches = _sorted_pairs(units_by_doc[doc_a], units_by_doc[doc_b], require_different_nodes=False)
        matches = [item for item in matches if item[0] > 0.05]
        if not matches:
            continue
        selected.append(matches[0])
        extras.extend(matches[1:])

    extras = _dedupe_pair_options(extras, selected)
    while len(selected) < 12 and extras:
        selected.append(extras.pop(0))

    rows: list[CandidatePair] = []
    for idx, (score, unit_a, unit_b) in enumerate(selected[:12], start=1):
        rows.append(
            _candidate_row(
                pair_id=f"PARA{idx:02d}",
                group="paraphrase",
                unit_a=unit_a,
                unit_b=unit_b,
                expected_label="merge",
                notes=f"paired core/paraphrase docs; lexical_overlap={score:.3f}; canonical_a={unit_a.canonical_node_id}; canonical_b={unit_b.canonical_node_id}",
            )
        )
    return rows


def _select_boundary_pairs(units_by_doc: dict[str, list[UnitRecord]]) -> list[CandidatePair]:
    """Select 12 boundary candidates expected not to merge."""
    selected: list[tuple[float, UnitRecord, UnitRecord]] = []

    # First take one strong within-document boundary contrast from each boundary document.
    for index in range(1, 9):
        doc_id = _find_doc(units_by_doc, f"d{index:02d}_")
        pairs = _sorted_within_doc_pairs(units_by_doc[doc_id])
        if pairs:
            selected.append(pairs[0])

    # Then add four cross-document boundary contrasts with strong lexical similarity.
    boundary_units = [unit for doc_id, units in units_by_doc.items() if doc_id.startswith("d") for unit in units]
    non_boundary_units = [unit for doc_id, units in units_by_doc.items() if not doc_id.startswith("d") for unit in units]
    cross_pairs = []
    for unit_a in boundary_units:
        for unit_b in non_boundary_units:
            score = _lexical_overlap(unit_a.text, unit_b.text)
            if score >= 0.2 and unit_a.canonical_node_id != unit_b.canonical_node_id:
                cross_pairs.append((score, unit_a, unit_b))
    cross_pairs.sort(key=lambda item: item[0], reverse=True)
    for score, unit_a, unit_b in cross_pairs:
        if len(selected) >= 12:
            break
        key = (unit_a.doc_id, unit_a.unit_id, unit_b.doc_id, unit_b.unit_id)
        existing = {
            (left.doc_id, left.unit_id, right.doc_id, right.unit_id)
            for _, left, right in selected
        }
        if key in existing:
            continue
        selected.append((score, unit_a, unit_b))

    rows: list[CandidatePair] = []
    for idx, (score, unit_a, unit_b) in enumerate(selected[:12], start=1):
        rows.append(
            _candidate_row(
                pair_id=f"BOUND{idx:02d}",
                group="boundary",
                unit_a=unit_a,
                unit_b=unit_b,
                expected_label="do_not_merge",
                notes=f"boundary contrast; lexical_overlap={score:.3f}; canonical_a={unit_a.canonical_node_id}; canonical_b={unit_b.canonical_node_id}",
            )
        )
    return rows


def _select_mixed_pairs(units_by_doc: dict[str, list[UnitRecord]]) -> list[CandidatePair]:
    """Select 8 mixed/update candidates with intentionally ambiguous expectation."""
    anchor_units = [unit for doc_id, units in units_by_doc.items() if doc_id.startswith(("a", "b")) for unit in units]
    rows: list[CandidatePair] = []
    for index in range(1, 9):
        doc_id = _find_doc(units_by_doc, f"c{index:02d}_")
        options = _sorted_pairs(units_by_doc[doc_id], anchor_units, require_different_docs=True)
        if not options:
            raise SystemExit(f"No mixed/update candidate found for {doc_id}")
        score, unit_a, unit_b = options[0]
        rows.append(
            _candidate_row(
                pair_id=f"MIX{index:02d}",
                group="mixed_update",
                unit_a=unit_a,
                unit_b=unit_b,
                expected_label="",
                notes=f"update/mixed candidate; lexical_overlap={score:.3f}; canonical_a={unit_a.canonical_node_id}; canonical_b={unit_b.canonical_node_id}",
            )
        )
    return rows


def _sorted_pairs(
    left_units: list[UnitRecord],
    right_units: list[UnitRecord],
    *,
    require_different_nodes: bool | None = None,
    require_different_docs: bool = False,
) -> list[tuple[float, UnitRecord, UnitRecord]]:
    """Return candidate cross-document pairs sorted by lexical overlap."""
    pairs: list[tuple[float, UnitRecord, UnitRecord]] = []
    for unit_a in left_units:
        for unit_b in right_units:
            if require_different_docs and unit_a.doc_id == unit_b.doc_id:
                continue
            if require_different_nodes is True and unit_a.canonical_node_id == unit_b.canonical_node_id:
                continue
            score = _lexical_overlap(unit_a.text, unit_b.text)
            pairs.append((score, unit_a, unit_b))
    pairs.sort(key=lambda item: (item[0], item[1].text != item[2].text), reverse=True)
    return pairs


def _sorted_within_doc_pairs(units: list[UnitRecord]) -> list[tuple[float, UnitRecord, UnitRecord]]:
    """Return within-document pairs sorted by lexical overlap and distinct canonical outcome."""
    pairs: list[tuple[float, UnitRecord, UnitRecord]] = []
    for index, unit_a in enumerate(units):
        for unit_b in units[index + 1 :]:
            if unit_a.canonical_node_id == unit_b.canonical_node_id:
                continue
            score = _lexical_overlap(unit_a.text, unit_b.text)
            pairs.append((score, unit_a, unit_b))
    pairs.sort(key=lambda item: item[0], reverse=True)
    return pairs


def _dedupe_pair_options(
    options: list[tuple[float, UnitRecord, UnitRecord]],
    already_selected: list[tuple[float, UnitRecord, UnitRecord]],
) -> list[tuple[float, UnitRecord, UnitRecord]]:
    """Deduplicate pair options against already selected rows."""
    existing = {
        (left.doc_id, left.unit_id, right.doc_id, right.unit_id)
        for _, left, right in already_selected
    }
    deduped: list[tuple[float, UnitRecord, UnitRecord]] = []
    seen = set(existing)
    for item in sorted(options, key=lambda value: value[0], reverse=True):
        _, left, right = item
        key = (left.doc_id, left.unit_id, right.doc_id, right.unit_id)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _candidate_row(
    *,
    pair_id: str,
    group: str,
    unit_a: UnitRecord,
    unit_b: UnitRecord,
    expected_label: str,
    notes: str,
) -> CandidatePair:
    """Create one audit row with inferred system outcome."""
    system_outcome = "merge" if unit_a.canonical_node_id and unit_a.canonical_node_id == unit_b.canonical_node_id else "do_not_merge"
    return CandidatePair(
        pair_id=pair_id,
        group=group,
        doc_a=unit_a.doc_id,
        unit_a=f"{unit_a.unit_id}: {unit_a.text}",
        doc_b=unit_b.doc_id,
        unit_b=f"{unit_b.unit_id}: {unit_b.text}",
        expected_label=expected_label,
        system_outcome=system_outcome,
        judgment="",
        notes=notes,
    )


def _template_rows(rows: list[CandidatePair]) -> list[CandidatePair]:
    """Return a simplified template variant for human annotation."""
    return [
        CandidatePair(
            pair_id=row.pair_id,
            group=row.group,
            doc_a=row.doc_a,
            unit_a=_strip_unit_prefix(row.unit_a),
            doc_b=row.doc_b,
            unit_b=_strip_unit_prefix(row.unit_b),
            expected_label=row.expected_label,
            system_outcome=row.system_outcome,
            judgment="",
            notes="",
        )
        for row in rows
    ]


def _write_review_csv(path: Path, rows: list[CandidatePair]) -> None:
    """Write the reviewer-focused CSV with explicit canonical-node identifiers."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "pair_id",
                "group",
                "document_id_a",
                "canonical_node_id_a",
                "unit_a",
                "document_id_b",
                "canonical_node_id_b",
                "unit_b",
                "expected_label",
                "system_outcome",
                "judgment",
                "notes",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "pair_id": row.pair_id,
                    "group": row.group,
                    "document_id_a": row.doc_a,
                    "canonical_node_id_a": _canonical_id_from_notes(row.notes, "canonical_a"),
                    "unit_a": _strip_unit_prefix(row.unit_a),
                    "document_id_b": row.doc_b,
                    "canonical_node_id_b": _canonical_id_from_notes(row.notes, "canonical_b"),
                    "unit_b": _strip_unit_prefix(row.unit_b),
                    "expected_label": row.expected_label,
                    "system_outcome": row.system_outcome,
                    "judgment": row.judgment,
                    "notes": row.notes,
                }
            )


def _strip_unit_prefix(value: str) -> str:
    """Remove the `uX:` prefix for the human-review template."""
    parts = value.split(": ", 1)
    return parts[1] if len(parts) == 2 else value


def _canonical_id_from_notes(notes: str, key: str) -> str:
    """Extract canonical node ids encoded in the candidate notes."""
    marker = f"{key}="
    for part in notes.split(";"):
        item = part.strip()
        if item.startswith(marker):
            return item[len(marker) :]
    return ""


def _find_doc(units_by_doc: dict[str, list[UnitRecord]], prefix: str) -> str:
    """Find the unique document id matching a prefix."""
    matches = [doc_id for doc_id in units_by_doc if doc_id.startswith(prefix)]
    if len(matches) != 1:
        raise SystemExit(f"Expected one document for prefix {prefix}, found {matches}")
    return matches[0]


def _lexical_overlap(text_a: str, text_b: str) -> float:
    """Compute a simple token-overlap score for audit candidate ranking."""
    tokens_a = {token for token in re.findall(r"[a-z0-9]+", text_a.lower()) if token not in STOPWORDS}
    tokens_b = {token for token in re.findall(r"[a-z0-9]+", text_b.lower()) if token not in STOPWORDS}
    if not tokens_a and not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _write_csv(path: Path, rows: list[CandidatePair]) -> None:
    """Write candidate rows to CSV."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "pair_id",
                "group",
                "doc_a",
                "unit_a",
                "doc_b",
                "unit_b",
                "expected_label",
                "system_outcome",
                "judgment",
                "notes",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "pair_id": row.pair_id,
                    "group": row.group,
                    "doc_a": row.doc_a,
                    "unit_a": row.unit_a,
                    "doc_b": row.doc_b,
                    "unit_b": row.unit_b,
                    "expected_label": row.expected_label,
                    "system_outcome": row.system_outcome,
                    "judgment": row.judgment,
                    "notes": row.notes,
                }
            )


if __name__ == "__main__":
    raise SystemExit(main())
