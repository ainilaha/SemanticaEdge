"""Global graph merge stage for exact node reuse and append-only edges."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
from networkx.readwrite import json_graph

from src.utils.files import ensure_directory, write_json


@dataclass(slots=True)
class GlobalGraphMergeResult:
    """Summary of one document-graph merge into the global graph."""

    new_nodes_added: int
    reused_nodes: int
    new_edges_added: int
    total_nodes: int
    total_edges: int
    debug_records: list[dict[str, Any]]


GLOBAL_GRAPH_FILENAME = "global_graph.json"
TRAILING_PUNCTUATION = ".,!?:;"
WHITESPACE_PATTERN = re.compile(r"\s+")


def merge_into_global_graph(output_root: Path, backend_name: str, document_graph: nx.DiGraph) -> GlobalGraphMergeResult:
    """Merge one document graph into the backend-specific global graph."""
    global_graph_path = output_root / backend_name / GLOBAL_GRAPH_FILENAME
    global_graph = _load_global_graph(global_graph_path)

    canonical_index = _build_canonical_index(global_graph)
    node_mapping: dict[str, str] = {}
    debug_records: list[dict[str, Any]] = []
    new_nodes_added = 0
    reused_nodes = 0

    for document_node_id, attributes in document_graph.nodes(data=True):
        canonical_text = str(attributes.get("canonical_text", ""))
        normalized_canonical_text = _normalize_canonical_text(canonical_text)
        existing_node_id = canonical_index.get(normalized_canonical_text)
        if existing_node_id is not None:
            node_mapping[document_node_id] = existing_node_id
            reused_nodes += 1
            debug_records.append(
                {
                    "canonical_text": canonical_text,
                    "normalized_canonical_text": normalized_canonical_text,
                    "matched_global_node_id": existing_node_id,
                    "node_action": "reused",
                }
            )
            continue

        global_node_id = _next_global_node_id(global_graph)
        node_mapping[document_node_id] = global_node_id
        global_graph.add_node(global_node_id, **attributes)
        canonical_index[normalized_canonical_text] = global_node_id
        new_nodes_added += 1
        debug_records.append(
            {
                "canonical_text": canonical_text,
                "normalized_canonical_text": normalized_canonical_text,
                "matched_global_node_id": None,
                "node_action": "newly_added",
                "assigned_global_node_id": global_node_id,
            }
        )

    new_edges_added = 0
    for source_node_id, target_node_id, attributes in document_graph.edges(data=True):
        global_graph.add_edge(node_mapping[source_node_id], node_mapping[target_node_id], **attributes)
        new_edges_added += 1

    write_json(global_graph_path, json_graph.node_link_data(global_graph))
    return GlobalGraphMergeResult(
        new_nodes_added=new_nodes_added,
        reused_nodes=reused_nodes,
        new_edges_added=new_edges_added,
        total_nodes=global_graph.number_of_nodes(),
        total_edges=global_graph.number_of_edges(),
        debug_records=debug_records,
    )


def export_global_merge_debug(output_dir: Path, merge_result: GlobalGraphMergeResult) -> None:
    """Write per-document global merge diagnostics without altering main artifacts."""
    write_json(output_dir / "global_merge_debug.json", {"units": merge_result.debug_records})


def _load_global_graph(path: Path) -> nx.MultiDiGraph:
    """Load an existing global graph or create a new empty one."""
    if not path.exists():
        ensure_directory(path.parent)
        return nx.MultiDiGraph()

    payload = json.loads(path.read_text(encoding="utf-8"))
    return nx.MultiDiGraph(json_graph.node_link_graph(payload, directed=True, multigraph=True))


def _build_canonical_index(graph: nx.MultiDiGraph) -> dict[str, str]:
    """Index existing global nodes by normalized canonical text."""
    index: dict[str, str] = {}
    for node_id, attributes in graph.nodes(data=True):
        canonical_text = attributes.get("canonical_text")
        if not isinstance(canonical_text, str):
            continue
        index.setdefault(_normalize_canonical_text(canonical_text), str(node_id))
    return index


def _normalize_canonical_text(value: str) -> str:
    """Normalize canonical text for exact node reuse matching."""
    normalized = value.lower().strip()
    normalized = normalized.rstrip(TRAILING_PUNCTUATION)
    normalized = WHITESPACE_PATTERN.sub(" ", normalized)
    return normalized.strip()


def _next_global_node_id(graph: nx.MultiDiGraph) -> str:
    """Allocate the next stable global node identifier."""
    max_index = 0
    for node_id in graph.nodes:
        if isinstance(node_id, str) and node_id.startswith("g"):
            suffix = node_id[1:]
            if suffix.isdigit():
                max_index = max(max_index, int(suffix))
    return f"g{max_index + 1}"
