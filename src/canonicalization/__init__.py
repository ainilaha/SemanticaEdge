"""Canonicalization and equivalence helpers for semantic substrate updates."""

from .core import (
    CANONICALIZATION_MODES,
    canonical_edge_key,
    canonical_node_key,
    canonical_substrate_key,
    normalize_canonical_text,
)

__all__ = [
    "CANONICALIZATION_MODES",
    "canonical_edge_key",
    "canonical_node_key",
    "canonical_substrate_key",
    "normalize_canonical_text",
]
