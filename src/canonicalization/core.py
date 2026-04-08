"""Deterministic canonicalization helpers used across global substrate updates."""

from __future__ import annotations

import re

TRAILING_PUNCTUATION = ".,!?:;"
WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_canonical_text(value: str) -> str:
    """Normalize canonical text for exact equivalence and node reuse matching."""
    normalized = value.lower().strip()
    normalized = normalized.rstrip(TRAILING_PUNCTUATION)
    normalized = WHITESPACE_PATTERN.sub(" ", normalized)
    return normalized.strip()


def canonical_node_key(canonical_text: str) -> str:
    """Build the canonical node key from semantic text."""
    return normalize_canonical_text(canonical_text)


def canonical_edge_key(source_node_id: str, target_node_id: str, relation_type: str) -> tuple[str, str, str]:
    """Build the canonical edge key for substrate-level semantic relations."""
    return (source_node_id, target_node_id, relation_type)
