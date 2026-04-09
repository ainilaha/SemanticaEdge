"""Shared result types and IO helpers for substrate update modes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
from networkx.readwrite import json_graph

from src.utils.files import ensure_directory, write_json


@dataclass(slots=True)
class GlobalGraphMergeResult:
    """Summary of one document update into global semantic and provenance stores."""

    merge_mode: str
    new_nodes_added: int
    reused_nodes: int
    new_edges_added: int
    total_nodes: int
    total_edges: int
    new_canonical_nodes: int | None
    reused_canonical_nodes: int | None
    new_canonical_edges: int | None
    new_provenance_records: int
    canonical_total_nodes: int | None
    canonical_total_edges: int | None
    debug_records: list[dict[str, Any]]


GLOBAL_GRAPH_FILENAME = "global_graph.json"
GLOBAL_CANONICAL_GRAPH_FILENAME = "global_canonical_graph.json"
GLOBAL_PROVENANCE_FILENAME = "global_provenance.json"
GLOBAL_CANONICAL_CONSOLIDATION_DEBUG_FILENAME = "global_canonical_consolidation_debug.json"


def export_global_merge_debug(output_dir: Path, merge_result: GlobalGraphMergeResult) -> None:
    """Write per-document global merge diagnostics without altering main artifacts."""
    payload: dict[str, Any] = {
        "merge_mode": merge_result.merge_mode,
        "units": merge_result.debug_records,
    }
    if merge_result.merge_mode == "canonical":
        payload["canonical_update"] = {
            "new_canonical_nodes": merge_result.new_canonical_nodes,
            "reused_canonical_nodes": merge_result.reused_canonical_nodes,
            "new_canonical_edges": merge_result.new_canonical_edges,
            "new_provenance_records": merge_result.new_provenance_records,
            "canonical_total_nodes": merge_result.canonical_total_nodes,
            "canonical_total_edges": merge_result.canonical_total_edges,
        }
    else:
        payload["append_only_update"] = {
            "new_nodes_added": merge_result.new_nodes_added,
            "reused_nodes": merge_result.reused_nodes,
            "new_edges_added": merge_result.new_edges_added,
            "new_provenance_records": merge_result.new_provenance_records,
            "total_nodes": merge_result.total_nodes,
            "total_edges": merge_result.total_edges,
        }
    write_json(output_dir / "global_merge_debug.json", payload)


def load_global_graph(path: Path) -> nx.MultiDiGraph:
    """Load an existing global graph or create a new empty one."""
    if not path.exists():
        ensure_directory(path.parent)
        return nx.MultiDiGraph()

    payload = json.loads(path.read_text(encoding="utf-8"))
    return nx.MultiDiGraph(json_graph.node_link_graph(payload, directed=True, multigraph=True))


def load_canonical_graph(path: Path) -> nx.MultiDiGraph:
    """Load the canonical semantic graph or create a new empty substrate graph."""
    if not path.exists():
        ensure_directory(path.parent)
        return nx.MultiDiGraph()

    payload = json.loads(path.read_text(encoding="utf-8"))
    return nx.MultiDiGraph(json_graph.node_link_graph(payload, directed=True, multigraph=True))


def next_global_node_id(graph: nx.MultiDiGraph) -> str:
    """Allocate the next stable global node identifier."""
    max_index = 0
    for node_id in graph.nodes:
        if isinstance(node_id, str) and node_id.startswith("g"):
            suffix = node_id[1:]
            if suffix.isdigit():
                max_index = max(max_index, int(suffix))
    return f"g{max_index + 1}"
