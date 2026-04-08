"""Deterministic extraction-consistency checks for proposition-centered units."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.document_graph import remap_link_unit_ids
from src.schemas import ExtractionResultRecord, SemanticUnitRecord
from src.schemas.normalization import _normalize_canonical_text

AUXILIARY_TOKENS = {
    "a",
    "an",
    "the",
    "that",
    "this",
    "these",
    "those",
    "can",
    "could",
    "may",
    "might",
    "must",
    "should",
    "would",
    "will",
    "do",
    "does",
    "did",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "to",
}
TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")
PREDICATE_TOKENS = {
    "describes",
    "describe",
    "supports",
    "support",
    "enables",
    "enable",
    "causes",
    "cause",
    "defines",
    "define",
    "requires",
    "require",
    "observes",
    "observe",
    "includes",
    "include",
    "improves",
    "improve",
}


@dataclass(slots=True)
class ExtractionConsistencyResult:
    """Result of deterministic within-document extraction consistency checks."""

    extraction: ExtractionResultRecord
    unit_id_mapping: dict[str, str]
    debug_records: list[dict[str, Any]]


def stabilize_extraction_units(extraction: ExtractionResultRecord) -> ExtractionConsistencyResult:
    """Merge exact/trivial unit variants and return a stable unit ordering."""
    entries: list[_UnitEntry] = []
    debug_records: list[dict[str, Any]] = []

    for unit in extraction.units:
        normalized_canonical_text = _normalize_canonical_text(unit.canonical_text)
        variant_key = _variant_key(normalized_canonical_text)
        entries.append(
            _UnitEntry(
                unit=unit,
                normalized_canonical_text=normalized_canonical_text,
                variant_key=variant_key,
                input_index=len(entries),
            )
        )

    exact_index: dict[tuple[str, str], int] = {}
    variant_index: dict[tuple[str, str], int] = {}
    kept_entries: list[_UnitEntry] = []
    unit_id_mapping: dict[str, str] = {}

    for entry in sorted(entries, key=_entry_sort_key):
        exact_key = (entry.unit.unit_type, entry.normalized_canonical_text)
        if exact_key in exact_index:
            kept_entry = kept_entries[exact_index[exact_key]]
            unit_id_mapping[entry.unit.unit_id] = kept_entry.unit.unit_id
            debug_records.append(
                _debug_record(
                    entry,
                    action="merged",
                    merged_into_unit_id=kept_entry.unit.unit_id,
                    reason="exact_canonical_match",
                )
            )
            continue

        variant_key = (entry.unit.unit_type, entry.variant_key)
        if entry.variant_key and variant_key in variant_index:
            kept_entry = kept_entries[variant_index[variant_key]]
            if _is_safe_trivial_variant(entry, kept_entry):
                unit_id_mapping[entry.unit.unit_id] = kept_entry.unit.unit_id
                debug_records.append(
                    _debug_record(
                        entry,
                        action="merged",
                        merged_into_unit_id=kept_entry.unit.unit_id,
                        reason="trivial_canonical_variant",
                    )
                )
                continue

            debug_records.append(
                _debug_record(
                    entry,
                    action="flagged",
                    merged_into_unit_id=None,
                    reason="near_duplicate_variant",
                )
            )
        else:
            debug_records.append(
                _debug_record(
                    entry,
                    action="kept",
                    merged_into_unit_id=None,
                    reason="unique_unit",
                )
            )

        unit_id_mapping[entry.unit.unit_id] = entry.unit.unit_id
        exact_index[exact_key] = len(kept_entries)
        if entry.variant_key:
            variant_index[variant_key] = len(kept_entries)
        kept_entries.append(entry)

    kept_entries = _merge_truncation_variants(kept_entries, unit_id_mapping, debug_records)
    kept_entries = _merge_enumeration_variants(kept_entries, unit_id_mapping, debug_records)
    stabilized_units = [entry.unit for entry in sorted(kept_entries, key=_entry_sort_key)]
    return ExtractionConsistencyResult(
        extraction=ExtractionResultRecord(units=stabilized_units),
        unit_id_mapping=unit_id_mapping,
        debug_records=debug_records,
    )


@dataclass(slots=True)
class _UnitEntry:
    """Internal record for one extracted unit during consistency checks."""

    unit: SemanticUnitRecord
    normalized_canonical_text: str
    variant_key: str
    input_index: int


def _entry_sort_key(entry: _UnitEntry) -> tuple[str, int, str, str, str, int]:
    """Provide deterministic representative selection and output ordering."""
    return (
        entry.unit.source_span.strip().lower(),
        len(entry.normalized_canonical_text),
        entry.normalized_canonical_text,
        entry.unit.unit_type,
        entry.unit.unit_id,
        entry.input_index,
    )


def _variant_key(normalized_canonical_text: str) -> str:
    """Build a stopword-reduced key for trivial canonical-text variant detection."""
    tokens = TOKEN_PATTERN.findall(normalized_canonical_text.lower())
    filtered = [token for token in tokens if token not in AUXILIARY_TOKENS]
    return " ".join(filtered)


def _is_safe_trivial_variant(entry: _UnitEntry, kept_entry: _UnitEntry) -> bool:
    """Allow merges only for low-risk trivial variants."""
    if entry.normalized_canonical_text == kept_entry.normalized_canonical_text:
        return True
    if entry.variant_key != kept_entry.variant_key:
        return False
    return entry.unit.source_span.strip().lower() == kept_entry.unit.source_span.strip().lower()


def _merge_enumeration_variants(
    kept_entries: list[_UnitEntry],
    unit_id_mapping: dict[str, str],
    debug_records: list[dict[str, Any]],
) -> list[_UnitEntry]:
    """Merge list-style proposition variants that share one subject-predicate frame."""
    grouped: dict[tuple[str, str, str], list[_UnitEntry]] = {}
    passthrough: list[_UnitEntry] = []

    for entry in kept_entries:
        frame_parts = _frame_parts(entry.normalized_canonical_text)
        if frame_parts is None:
            passthrough.append(entry)
            continue
        frame, object_text = frame_parts
        if not _is_enumerable_object(object_text):
            passthrough.append(entry)
            continue
        group_key = (entry.unit.unit_type, entry.unit.source_span.strip().lower(), frame)
        grouped.setdefault(group_key, []).append(entry)

    merged_entries: list[_UnitEntry] = passthrough[:]
    for (_unit_type, _source_span, frame), group in grouped.items():
        group = sorted(group, key=_entry_sort_key)
        unique_objects = {(_frame_parts(entry.normalized_canonical_text) or ("", ""))[1] for entry in group}
        if len(group) < 2 or len(unique_objects) < 2:
            merged_entries.extend(group)
            continue

        representative = min(group, key=lambda entry: (entry.unit.unit_id, entry.input_index))
        merged_object_text = _format_enumeration(
            sorted(unique_objects)
        )
        merged_canonical_text = f"{frame} {merged_object_text}"
        merged_unit = SemanticUnitRecord(
            unit_id=representative.unit.unit_id,
            unit_type=representative.unit.unit_type,
            canonical_text=merged_canonical_text,
            label=merged_canonical_text,
            description=merged_canonical_text,
            source_span=representative.unit.source_span,
        )
        merged_entry = _UnitEntry(
            unit=merged_unit,
            normalized_canonical_text=merged_canonical_text,
            variant_key=_variant_key(merged_canonical_text),
            input_index=representative.input_index,
        )
        merged_entries.append(merged_entry)
        unit_id_mapping[representative.unit.unit_id] = representative.unit.unit_id

        _update_debug_record(
            debug_records,
            representative.unit.unit_id,
            action="kept",
            reason="enumeration_variant_group",
            merged_into_unit_id=None,
            merged_unit_ids=[entry.unit.unit_id for entry in group if entry.unit.unit_id != representative.unit.unit_id],
            merged_canonical_text=merged_canonical_text,
        )
        for entry in group:
            if entry.unit.unit_id == representative.unit.unit_id:
                continue
            unit_id_mapping[entry.unit.unit_id] = representative.unit.unit_id
            _update_debug_record(
                debug_records,
                entry.unit.unit_id,
                action="merged",
                reason="enumeration_variant_merge",
                merged_into_unit_id=representative.unit.unit_id,
                merged_unit_ids=None,
                merged_canonical_text=merged_canonical_text,
            )

    return merged_entries


def _merge_truncation_variants(
    kept_entries: list[_UnitEntry],
    unit_id_mapping: dict[str, str],
    debug_records: list[dict[str, Any]],
) -> list[_UnitEntry]:
    """Prefer the fuller proposition when one unit is a truncated prefix of another."""
    grouped: dict[tuple[str, str], list[_UnitEntry]] = {}
    for entry in kept_entries:
        group_key = (entry.unit.unit_type, entry.unit.source_span.strip().lower())
        grouped.setdefault(group_key, []).append(entry)

    merged_entries: list[_UnitEntry] = []
    for group in grouped.values():
        group = sorted(group, key=_entry_sort_key)
        dropped_unit_ids: set[str] = set()
        for candidate in group:
            if candidate.unit.unit_id in dropped_unit_ids:
                continue

            representative = candidate
            for other in group:
                if other.unit.unit_id == candidate.unit.unit_id or other.unit.unit_id in dropped_unit_ids:
                    continue
                if _is_truncation_variant(candidate.normalized_canonical_text, other.normalized_canonical_text):
                    representative = _prefer_fuller_entry(representative, other)

            merged_entries.append(representative)
            for other in group:
                if other.unit.unit_id == representative.unit.unit_id or other.unit.unit_id in dropped_unit_ids:
                    continue
                if _is_truncation_variant(other.normalized_canonical_text, representative.normalized_canonical_text):
                    dropped_unit_ids.add(other.unit.unit_id)
                    unit_id_mapping[other.unit.unit_id] = representative.unit.unit_id
                    _update_debug_record(
                        debug_records,
                        representative.unit.unit_id,
                        action="kept",
                        reason="truncation_variant_group",
                        merged_into_unit_id=None,
                        merged_unit_ids=_append_unique_merged_unit_id(
                            debug_records,
                            representative.unit.unit_id,
                            other.unit.unit_id,
                        ),
                        merged_canonical_text=representative.unit.canonical_text,
                    )
                    _update_debug_record(
                        debug_records,
                        other.unit.unit_id,
                        action="merged",
                        reason="truncation_variant_merge",
                        merged_into_unit_id=representative.unit.unit_id,
                        merged_unit_ids=None,
                        merged_canonical_text=representative.unit.canonical_text,
                    )
        merged_entries.extend(
            entry
            for entry in group
            if entry.unit.unit_id not in dropped_unit_ids
            and entry.unit.unit_id not in {item.unit.unit_id for item in merged_entries}
        )

    return sorted(
        {entry.unit.unit_id: entry for entry in merged_entries}.values(),
        key=_entry_sort_key,
    )


def _frame_parts(normalized_canonical_text: str) -> tuple[str, str] | None:
    """Split canonical text into a subject-predicate frame and an object phrase."""
    tokens = normalized_canonical_text.split()
    for index, token in enumerate(tokens):
        if token in PREDICATE_TOKENS and index > 0 and index < len(tokens) - 1:
            frame = " ".join(tokens[: index + 1])
            object_text = " ".join(tokens[index + 1 :])
            return frame, object_text
    return None


def _is_enumerable_object(object_text: str) -> bool:
    """Restrict enumeration merging to simple object phrases."""
    return bool(object_text) and "," not in object_text and " and " not in object_text and " or " not in object_text


def _format_enumeration(items: list[str]) -> str:
    """Format a stable enumerated object phrase."""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _is_truncation_variant(shorter_text: str, longer_text: str) -> bool:
    """Detect low-risk prefix truncations where the longer text preserves essential meaning."""
    if shorter_text == longer_text:
        return False
    if not longer_text.startswith(f"{shorter_text} "):
        return False

    suffix = longer_text[len(shorter_text) :].strip()
    if not suffix:
        return False

    essential_tail_markers = (
        "into ",
        "with ",
        "through ",
        "by ",
        "for ",
        "from ",
        "via ",
        "using ",
        "as ",
        "under ",
        "to ",
    )
    return any(suffix.startswith(marker) for marker in essential_tail_markers)


def _prefer_fuller_entry(first: _UnitEntry, second: _UnitEntry) -> _UnitEntry:
    """Choose the fuller proposition deterministically."""
    if len(second.normalized_canonical_text) > len(first.normalized_canonical_text):
        return second
    if len(second.normalized_canonical_text) < len(first.normalized_canonical_text):
        return first
    return min(first, second, key=_entry_sort_key)


def _debug_record(
    entry: _UnitEntry,
    *,
    action: str,
    merged_into_unit_id: str | None,
    reason: str,
) -> dict[str, Any]:
    """Create one stable debug record for extraction consistency diagnostics."""
    return {
        "unit_id": entry.unit.unit_id,
        "original_canonical_text": entry.unit.canonical_text,
        "normalized_canonical_text": entry.normalized_canonical_text,
        "action": action,
        "merged_into_unit_id": merged_into_unit_id,
        "reason": reason,
    }


def _update_debug_record(
    debug_records: list[dict[str, Any]],
    unit_id: str,
    *,
    action: str,
    reason: str,
    merged_into_unit_id: str | None,
    merged_unit_ids: list[str] | None,
    merged_canonical_text: str | None,
) -> None:
    """Update an existing debug record for a merged enumeration group."""
    for record in debug_records:
        if record.get("unit_id") != unit_id:
            continue
        record["action"] = action
        record["reason"] = reason
        record["merged_into_unit_id"] = merged_into_unit_id
        if merged_unit_ids is not None:
            record["merged_unit_ids"] = merged_unit_ids
        if merged_canonical_text is not None:
            record["merged_canonical_text"] = merged_canonical_text
        return


def _append_unique_merged_unit_id(
    debug_records: list[dict[str, Any]],
    unit_id: str,
    merged_unit_id: str,
) -> list[str]:
    """Append one merged unit ID to the kept-unit debug record without duplication."""
    for record in debug_records:
        if record.get("unit_id") != unit_id:
            continue
        existing = list(record.get("merged_unit_ids", []))
        if merged_unit_id not in existing:
            existing.append(merged_unit_id)
        return existing
    return [merged_unit_id]
