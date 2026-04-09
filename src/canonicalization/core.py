"""Deterministic canonicalization helpers used across global substrate updates."""

from __future__ import annotations

import re

TRAILING_PUNCTUATION = ".,!?:;"
WHITESPACE_PATTERN = re.compile(r"\s+")
COMMA_PATTERN = re.compile(r"\s*,\s*")
EXTRACTED_UNITS_PATTERN = re.compile(r"\bextracted units\b")
BETTER_DOWNSTREAM_INTERPRETATION_PATTERN = re.compile(r"\bbetter downstream interpretation\b")
OPTIONAL_MODIFIER_PATTERN = re.compile(r"\b(better|downstream|resulting)\b")
RESULT_GRAPH_SUPPORTS_PATTERN = re.compile(r"^result graph supports\b")
ENUMERATION_SEPARATOR_PATTERN = re.compile(r"(?:\s*,\s*|\s+\b(?:or|and)\b\s+)")
WHEN_TEMPLATE_PATTERN = re.compile(r"^when\s+(.+?),\s*(.+)$")
HELPS_TEMPLATE_PATTERN = re.compile(r"^(.+?)\s+helps\s+(.+)$")
IMPROVES_TEMPLATE_PATTERN = re.compile(r"^(.+?)\s+improves\s+(.+)$")
CANONICALIZATION_MODES = {"full", "weak"}

def normalize_canonical_text(value: str, *, mode: str = "full") -> str:
    """Normalize canonical text for exact equivalence and node reuse matching."""
    _validate_mode(mode)
    if mode == "weak":
        return _weak_normalize_canonical_text(value)

    normalized = value.lower().strip()
    normalized = normalized.rstrip(TRAILING_PUNCTUATION)
    normalized = WHITESPACE_PATTERN.sub(" ", normalized)
    return normalized.strip()


def canonical_node_key(canonical_text: str, *, mode: str = "full") -> str:
    """Build the canonical node key from semantic text."""
    return normalize_canonical_text(canonical_text, mode=mode)


def canonical_substrate_key(canonical_text: str, *, mode: str = "full") -> str:
    """Build a stronger canonical key for safe substrate-level node consolidation.

    Allowed deterministic rewrites:
    - punctuation and comma-list formatting collapse
    - `extracted units` -> `units`
    - `better downstream interpretation` -> `interpretation`
    - optional modifiers `better`, `downstream`, `resulting` are removed
    - `result graph supports X` -> `graph supports X`
    - list formatting `A, B, C`, `A B C`, and `A or B or C` collapse
    - `when X, Y` -> `X enables Y`
    - `X improves Y` -> `X causes improved Y`
    - `X helps Y` -> `X enables Y`
    """
    _validate_mode(mode)
    if mode == "weak":
        return _weak_normalize_canonical_text(canonical_text)

    normalized = normalize_canonical_text(canonical_text, mode=mode)
    normalized = _apply_structured_templates(normalized)
    normalized = _apply_structured_rewrites(normalized)
    normalized = WHITESPACE_PATTERN.sub(" ", normalized)
    return normalized.strip()


def canonical_edge_key(source_node_id: str, target_node_id: str, relation_type: str) -> tuple[str, str, str]:
    """Build the canonical edge key for substrate-level semantic relations."""
    return (source_node_id, target_node_id, relation_type)


def _apply_structured_templates(value: str) -> str:
    """Normalize a small set of safe canonical proposition templates."""
    when_match = WHEN_TEMPLATE_PATTERN.match(value)
    if when_match is not None:
        mechanism = normalize_canonical_text(when_match.group(1))
        outcome = normalize_canonical_text(when_match.group(2))
        value = f"{mechanism} enables {outcome}"

    helps_match = HELPS_TEMPLATE_PATTERN.match(value)
    if helps_match is not None:
        subject = normalize_canonical_text(helps_match.group(1))
        outcome = normalize_canonical_text(helps_match.group(2))
        value = f"{subject} enables {outcome}"

    improves_match = IMPROVES_TEMPLATE_PATTERN.match(value)
    if improves_match is not None:
        subject = normalize_canonical_text(improves_match.group(1))
        outcome = normalize_canonical_text(improves_match.group(2))
        value = f"{subject} causes improved {outcome}"

    return value


def _apply_structured_rewrites(value: str) -> str:
    """Apply safe phrase-level rewrites before final canonical-key generation."""
    normalized = BETTER_DOWNSTREAM_INTERPRETATION_PATTERN.sub("interpretation", value)
    normalized = EXTRACTED_UNITS_PATTERN.sub("units", normalized)
    normalized = OPTIONAL_MODIFIER_PATTERN.sub("", normalized)
    normalized = RESULT_GRAPH_SUPPORTS_PATTERN.sub("graph supports", normalized)
    normalized = COMMA_PATTERN.sub(" ", normalized)
    normalized = ENUMERATION_SEPARATOR_PATTERN.sub(" ", normalized)
    normalized = WHITESPACE_PATTERN.sub(" ", normalized)
    return normalized.strip()


def _weak_normalize_canonical_text(value: str) -> str:
    """Apply only minimal normalization for the weak ablation mode."""
    normalized = value.lower().strip()
    normalized = WHITESPACE_PATTERN.sub(" ", normalized)
    return normalized.strip()


def _validate_mode(mode: str) -> None:
    """Validate canonicalization mode names eagerly."""
    if mode not in CANONICALIZATION_MODES:
        raise ValueError(f"Unsupported canonicalization mode: {mode}")
