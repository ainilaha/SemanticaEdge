"""Append-only substrate updater with no canonical reuse or structural deduplication."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
from networkx.readwrite import json_graph

from src.global_merge.base import (
    GLOBAL_GRAPH_FILENAME,
    GLOBAL_PROVENANCE_FILENAME,
    GlobalGraphMergeResult,
    load_global_graph,
    next_global_node_id,
)
from src.provenance import load_provenance_records, next_provenance_id, save_provenance_records
from src.utils.files import write_json


def merge_into_append_only_graph(
    output_root: Path,
    storage_name: str | Path,
    document_graph: nx.DiGraph,
) -> GlobalGraphMergeResult:
    """Append one document graph to a naive global store with fresh nodes and edges."""
    global_graph_path = output_root / storage_name / GLOBAL_GRAPH_FILENAME
    provenance_path = output_root / storage_name / GLOBAL_PROVENANCE_FILENAME

    global_graph = load_global_graph(global_graph_path)
    provenance_records = load_provenance_records(provenance_path)
    node_mapping: dict[str, str] = {}
    debug_records: list[dict[str, object]] = []

    for document_node_id, attributes in document_graph.nodes(data=True):
        global_node_id = next_global_node_id(global_graph)
        node_mapping[str(document_node_id)] = global_node_id
        global_graph.add_node(global_node_id, **attributes)
        debug_records.append(
            {
                "canonical_text": str(attributes.get("canonical_text", "")),
                "normalized_canonical_text": None,
                "matched_global_node_id": None,
                "matched_canonical_node_id": None,
                "node_action": "newly_added",
                "assigned_global_node_id": global_node_id,
            }
        )

    new_edges_added = 0
    new_provenance_records = 0
    document_id = str(document_graph.graph.get("document_id", "unknown"))
    for source_node_id, target_node_id, attributes in document_graph.edges(data=True):
        mapped_source = node_mapping[str(source_node_id)]
        mapped_target = node_mapping[str(target_node_id)]
        global_graph.add_edge(mapped_source, mapped_target, **attributes)
        new_edges_added += 1

        provenance_records.append(
            {
                "provenance_id": next_provenance_id(provenance_records),
                "document_id": document_id,
                "document_source_unit_id": source_node_id,
                "document_target_unit_id": target_node_id,
                "canonical_source_node_id": mapped_source,
                "canonical_target_node_id": mapped_target,
                "relation_type": str(attributes.get("relation_type", "")),
                "evidence": str(attributes.get("evidence", "")),
            }
        )
        new_provenance_records += 1

    write_json(global_graph_path, json_graph.node_link_data(global_graph))
    save_provenance_records(provenance_path, provenance_records)
    return GlobalGraphMergeResult(
        merge_mode="append_only",
        new_nodes_added=document_graph.number_of_nodes(),
        reused_nodes=0,
        new_edges_added=new_edges_added,
        total_nodes=global_graph.number_of_nodes(),
        total_edges=global_graph.number_of_edges(),
        new_canonical_nodes=None,
        reused_canonical_nodes=None,
        new_canonical_edges=None,
        new_provenance_records=new_provenance_records,
        canonical_total_nodes=None,
        canonical_total_edges=None,
        debug_records=debug_records,
    )
