"""Compatibility wrapper for per-document graph construction."""

from __future__ import annotations

import networkx as nx

from src.schemas import DocumentRecord
from src.provenance import append_edge_with_provenance


def build_semantic_graph(document: DocumentRecord) -> nx.DiGraph:
    """Build a directed semantic graph from a validated document record."""
    graph = nx.DiGraph(document_id=document.document_id, title=document.title)

    for unit in document.units:
        graph.add_node(
            unit.unit_id,
            unit_type=unit.unit_type,
            canonical_text=unit.canonical_text,
            label=unit.label,
            description=unit.description,
        )

    for link in document.links:
        append_edge_with_provenance(
            graph=graph,
            source_unit_id=link.source_unit_id,
            target_unit_id=link.target_unit_id,
            relation_type=link.relation_type,
            evidence=link.evidence,
        )

    return graph
