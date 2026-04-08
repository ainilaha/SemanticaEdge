"""Controlled ontology for semantic unit and relation validation."""

from __future__ import annotations

ALLOWED_RELATION_TYPES: tuple[str, ...] = (
    "defines",
    "describes",
    "supports",
    "contradicts",
    "causes",
    "enables",
    "part_of",
    "related_to",
)

ALLOWED_UNIT_TYPES: tuple[str, ...] = (
    "concept",
    "entity",
    "observation",
    "method",
    "claim",
)
