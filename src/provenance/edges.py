"""Helpers for storing edge evidence and repeated-edge provenance consistently."""

from __future__ import annotations

from typing import Any


def edge_attributes(*, relation_type: str, evidence: str) -> dict[str, Any]:
    """Build a stable edge payload for document and global graph edges."""
    return {
        "relation_type": relation_type,
        "evidence": evidence,
    }


def append_edge_with_provenance(graph: Any, source_unit_id: str, target_unit_id: str, *, relation_type: str, evidence: str) -> None:
    """Append one edge payload without changing current repeated-edge behavior."""
    graph.add_edge(
        source_unit_id,
        target_unit_id,
        **edge_attributes(relation_type=relation_type, evidence=evidence),
    )
