"""Canonical substrate update stage with separate semantic graph and provenance storage."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
from networkx.readwrite import json_graph

from src.canonicalization import canonical_edge_key, canonical_node_key, canonical_substrate_key, normalize_canonical_text
from src.provenance import load_provenance_records, next_provenance_id, save_provenance_records
from src.utils.files import ensure_directory, write_json


@dataclass(slots=True)
class GlobalGraphMergeResult:
    """Summary of one document update into global semantic and provenance stores."""

    new_nodes_added: int
    reused_nodes: int
    new_edges_added: int
    total_nodes: int
    total_edges: int
    new_canonical_nodes: int
    reused_canonical_nodes: int
    new_canonical_edges: int
    new_provenance_records: int
    canonical_total_nodes: int
    canonical_total_edges: int
    debug_records: list[dict[str, Any]]


GLOBAL_GRAPH_FILENAME = "global_graph.json"
GLOBAL_CANONICAL_GRAPH_FILENAME = "global_canonical_graph.json"
GLOBAL_PROVENANCE_FILENAME = "global_provenance.json"
GLOBAL_CANONICAL_CONSOLIDATION_DEBUG_FILENAME = "global_canonical_consolidation_debug.json"


def merge_into_global_graph(output_root: Path, backend_name: str, document_graph: nx.DiGraph) -> GlobalGraphMergeResult:
    """Apply the update operator U(G, D) to legacy, canonical, and provenance stores."""
    global_graph_path = output_root / backend_name / GLOBAL_GRAPH_FILENAME
    canonical_graph_path = output_root / backend_name / GLOBAL_CANONICAL_GRAPH_FILENAME
    provenance_path = output_root / backend_name / GLOBAL_PROVENANCE_FILENAME

    global_graph = _load_global_graph(global_graph_path)
    canonical_graph = _load_canonical_graph(canonical_graph_path)
    provenance_records = load_provenance_records(provenance_path)
    consolidation_debug_path = output_root / backend_name / GLOBAL_CANONICAL_CONSOLIDATION_DEBUG_FILENAME

    canonical_index = _build_canonical_index(global_graph)
    canonical_substrate_index = _build_canonical_substrate_index(canonical_graph)
    preexisting_canonical_node_ids = {str(node_id) for node_id in canonical_graph.nodes}
    preexisting_canonical_edge_keys = _canonical_edge_keys(canonical_graph)
    node_mapping: dict[str, str] = {}
    canonical_node_mapping: dict[str, str] = {}
    debug_records: list[dict[str, Any]] = []
    new_nodes_added = 0
    reused_nodes = 0
    new_canonical_nodes = 0
    reused_canonical_nodes = 0

    for document_node_id, attributes in document_graph.nodes(data=True):
        canonical_text = str(attributes.get("canonical_text", ""))
        normalized_canonical_text = normalize_canonical_text(canonical_text)
        existing_node_id = canonical_index.get(normalized_canonical_text)
        canonical_node_id = canonical_substrate_index.get(canonical_substrate_key(canonical_text))
        if existing_node_id is not None:
            node_mapping[document_node_id] = existing_node_id
            reused_nodes += 1
            if canonical_node_id is None:
                canonical_node_id = _next_global_node_id(canonical_graph)
                canonical_graph.add_node(
                    canonical_node_id,
                    **attributes,
                    canonical_key=canonical_node_key(canonical_text),
                    canonical_substrate_key=canonical_substrate_key(canonical_text),
                )
                canonical_substrate_index[canonical_substrate_key(canonical_text)] = canonical_node_id
                new_canonical_nodes += 1
            else:
                reused_canonical_nodes += 1
            canonical_node_mapping[document_node_id] = canonical_node_id
            debug_records.append(
                {
                    "canonical_text": canonical_text,
                    "normalized_canonical_text": normalized_canonical_text,
                    "matched_global_node_id": existing_node_id,
                    "matched_canonical_node_id": canonical_node_id,
                    "node_action": "reused",
                }
            )
            continue

        global_node_id = _next_global_node_id(global_graph)
        node_mapping[document_node_id] = global_node_id
        global_graph.add_node(global_node_id, **attributes)
        canonical_index[normalized_canonical_text] = global_node_id
        new_nodes_added += 1

        if canonical_node_id is None:
            canonical_node_id = _next_global_node_id(canonical_graph)
            canonical_graph.add_node(
                canonical_node_id,
                **attributes,
                canonical_key=canonical_node_key(canonical_text),
                canonical_substrate_key=canonical_substrate_key(canonical_text),
            )
            canonical_substrate_index[canonical_substrate_key(canonical_text)] = canonical_node_id
            new_canonical_nodes += 1
        else:
            reused_canonical_nodes += 1
        canonical_node_mapping[document_node_id] = canonical_node_id

        debug_records.append(
            {
                "canonical_text": canonical_text,
                "normalized_canonical_text": normalized_canonical_text,
                "matched_global_node_id": None,
                "matched_canonical_node_id": canonical_node_id,
                "node_action": "newly_added",
                "assigned_global_node_id": global_node_id,
            }
        )

    new_edges_added = 0
    new_canonical_edges = 0
    new_provenance_records = 0
    document_id = str(document_graph.graph.get("document_id", "unknown"))
    for source_node_id, target_node_id, attributes in document_graph.edges(data=True):
        global_graph.add_edge(node_mapping[source_node_id], node_mapping[target_node_id], **attributes)
        new_edges_added += 1

        canonical_source_id = canonical_node_mapping[source_node_id]
        canonical_target_id = canonical_node_mapping[target_node_id]
        relation_type = str(attributes.get("relation_type", ""))
        evidence = str(attributes.get("evidence", ""))
        edge_key = canonical_edge_key(canonical_source_id, canonical_target_id, relation_type)
        if not canonical_graph.has_edge(edge_key[0], edge_key[1], key=edge_key[2]):
            canonical_graph.add_edge(
                edge_key[0],
                edge_key[1],
                key=edge_key[2],
                relation_type=relation_type,
            )
            new_canonical_edges += 1

        provenance_records.append(
            {
                "provenance_id": next_provenance_id(provenance_records),
                "document_id": document_id,
                "document_source_unit_id": source_node_id,
                "document_target_unit_id": target_node_id,
                "canonical_source_node_id": canonical_source_id,
                "canonical_target_node_id": canonical_target_id,
                "relation_type": relation_type,
                "evidence": evidence,
            }
        )
        new_provenance_records += 1

    canonical_graph, provenance_records, consolidation_debug_records = _consolidate_canonical_substrate(
        canonical_graph,
        provenance_records,
        preexisting_canonical_node_ids,
    )
    final_canonical_mapping = {
        document_node_id: _resolve_surviving_node_id(canonical_node_mapping[document_node_id], consolidation_debug_records)
        for document_node_id in canonical_node_mapping
    }
    final_canonical_node_ids = list(final_canonical_mapping.values())
    new_canonical_nodes = sum(1 for node_id in final_canonical_node_ids if node_id not in preexisting_canonical_node_ids)
    reused_canonical_nodes = len(final_canonical_node_ids) - new_canonical_nodes
    new_canonical_edges = len(_canonical_edge_keys(canonical_graph) - preexisting_canonical_edge_keys)

    write_json(global_graph_path, json_graph.node_link_data(global_graph))
    write_json(canonical_graph_path, json_graph.node_link_data(canonical_graph))
    save_provenance_records(provenance_path, provenance_records)
    write_json(consolidation_debug_path, {"records": consolidation_debug_records})
    return GlobalGraphMergeResult(
        new_nodes_added=new_nodes_added,
        reused_nodes=reused_nodes,
        new_edges_added=new_edges_added,
        total_nodes=global_graph.number_of_nodes(),
        total_edges=global_graph.number_of_edges(),
        new_canonical_nodes=new_canonical_nodes,
        reused_canonical_nodes=reused_canonical_nodes,
        new_canonical_edges=new_canonical_edges,
        new_provenance_records=new_provenance_records,
        canonical_total_nodes=canonical_graph.number_of_nodes(),
        canonical_total_edges=canonical_graph.number_of_edges(),
        debug_records=debug_records,
    )


def export_global_merge_debug(output_dir: Path, merge_result: GlobalGraphMergeResult) -> None:
    """Write per-document global merge diagnostics without altering main artifacts."""
    write_json(
        output_dir / "global_merge_debug.json",
        {
            "units": merge_result.debug_records,
            "canonical_update": {
                "new_canonical_nodes": merge_result.new_canonical_nodes,
                "reused_canonical_nodes": merge_result.reused_canonical_nodes,
                "new_canonical_edges": merge_result.new_canonical_edges,
                "new_provenance_records": merge_result.new_provenance_records,
                "canonical_total_nodes": merge_result.canonical_total_nodes,
                "canonical_total_edges": merge_result.canonical_total_edges,
            },
        },
    )


def _load_global_graph(path: Path) -> nx.MultiDiGraph:
    """Load an existing global graph or create a new empty one."""
    if not path.exists():
        ensure_directory(path.parent)
        return nx.MultiDiGraph()

    payload = json.loads(path.read_text(encoding="utf-8"))
    return nx.MultiDiGraph(json_graph.node_link_graph(payload, directed=True, multigraph=True))


def _load_canonical_graph(path: Path) -> nx.MultiDiGraph:
    """Load the canonical semantic graph or create a new empty substrate graph."""
    if not path.exists():
        ensure_directory(path.parent)
        return nx.MultiDiGraph()

    payload = json.loads(path.read_text(encoding="utf-8"))
    return nx.MultiDiGraph(json_graph.node_link_graph(payload, directed=True, multigraph=True))


def _build_canonical_index(graph: nx.Graph) -> dict[str, str]:
    """Index existing global nodes by normalized canonical text."""
    index: dict[str, str] = {}
    for node_id, attributes in graph.nodes(data=True):
        canonical_text = attributes.get("canonical_text")
        if not isinstance(canonical_text, str):
            continue
        index.setdefault(normalize_canonical_text(canonical_text), str(node_id))
    return index


def _build_canonical_substrate_index(graph: nx.Graph) -> dict[str, str]:
    """Index canonical substrate nodes by stronger deterministic equivalence keys."""
    index: dict[str, str] = {}
    for node_id, attributes in graph.nodes(data=True):
        canonical_text = attributes.get("canonical_text")
        if not isinstance(canonical_text, str):
            continue
        index.setdefault(canonical_substrate_key(canonical_text), str(node_id))
    return index


def _consolidate_canonical_substrate(
    canonical_graph: nx.MultiDiGraph,
    provenance_records: list[dict[str, Any]],
    preexisting_canonical_node_ids: set[str],
) -> tuple[nx.MultiDiGraph, list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge semantically trivial canonical-node duplicates under the stronger key."""
    grouped_node_ids: dict[str, list[str]] = {}
    for node_id, attributes in canonical_graph.nodes(data=True):
        canonical_text = attributes.get("canonical_text")
        if not isinstance(canonical_text, str):
            continue
        grouped_node_ids.setdefault(canonical_substrate_key(canonical_text), []).append(str(node_id))

    merge_map: dict[str, str] = {}
    debug_records: list[dict[str, Any]] = []
    for node_ids in grouped_node_ids.values():
        if len(node_ids) < 2:
            continue
        survivor_id = _choose_surviving_canonical_node_id(canonical_graph, node_ids, preexisting_canonical_node_ids)
        for node_id in node_ids:
            if node_id == survivor_id:
                continue
            merge_map[node_id] = survivor_id
            debug_records.append(
                {
                    "old_canonical_node_id": node_id,
                    "old_canonical_text": canonical_graph.nodes[node_id].get("canonical_text"),
                    "surviving_canonical_node_id": survivor_id,
                    "reason": "canonical_substrate_key_match",
                }
            )

    if not merge_map:
        return canonical_graph, provenance_records, debug_records

    remapped_graph = nx.MultiDiGraph()
    for node_id, attributes in canonical_graph.nodes(data=True):
        surviving_node_id = merge_map.get(str(node_id), str(node_id))
        if remapped_graph.has_node(surviving_node_id):
            continue
        remapped_graph.add_node(surviving_node_id, **attributes)

    seen_edge_keys: set[tuple[str, str, str]] = set()
    for source_id, target_id, edge_key, attributes in canonical_graph.edges(keys=True, data=True):
        surviving_source = merge_map.get(str(source_id), str(source_id))
        surviving_target = merge_map.get(str(target_id), str(target_id))
        surviving_relation_type = str(attributes.get("relation_type", edge_key))
        semantic_edge_key = canonical_edge_key(surviving_source, surviving_target, surviving_relation_type)
        if semantic_edge_key in seen_edge_keys:
            continue
        seen_edge_keys.add(semantic_edge_key)
        remapped_graph.add_edge(
            semantic_edge_key[0],
            semantic_edge_key[1],
            key=semantic_edge_key[2],
            relation_type=surviving_relation_type,
        )

    remapped_provenance_records: list[dict[str, Any]] = []
    for record in provenance_records:
        remapped_record = dict(record)
        source_id = str(record.get("canonical_source_node_id"))
        target_id = str(record.get("canonical_target_node_id"))
        remapped_record["canonical_source_node_id"] = merge_map.get(source_id, source_id)
        remapped_record["canonical_target_node_id"] = merge_map.get(target_id, target_id)
        remapped_provenance_records.append(remapped_record)

    return remapped_graph, remapped_provenance_records, debug_records


def _choose_surviving_canonical_node_id(
    canonical_graph: nx.MultiDiGraph,
    node_ids: list[str],
    preexisting_canonical_node_ids: set[str],
) -> str:
    """Choose the surviving canonical node deterministically, preferring preexisting nodes."""
    return min(
        node_ids,
        key=lambda node_id: (
            0 if node_id in preexisting_canonical_node_ids else 1,
            len(str(canonical_graph.nodes[node_id].get("canonical_text", ""))),
            str(canonical_graph.nodes[node_id].get("canonical_text", "")),
            node_id,
        ),
    )


def _resolve_surviving_node_id(node_id: str, debug_records: list[dict[str, Any]]) -> str:
    """Resolve a canonical node through the latest consolidation mapping records."""
    current_id = node_id
    changed = True
    while changed:
        changed = False
        for record in debug_records:
            if record.get("old_canonical_node_id") == current_id:
                current_id = str(record["surviving_canonical_node_id"])
                changed = True
    return current_id


def _canonical_edge_keys(graph: nx.MultiDiGraph) -> set[tuple[str, str, str]]:
    """Collect canonical semantic edge keys from the canonical substrate graph."""
    edge_keys: set[tuple[str, str, str]] = set()
    for source_id, target_id, edge_key, attributes in graph.edges(keys=True, data=True):
        relation_type = str(attributes.get("relation_type", edge_key))
        edge_keys.add(canonical_edge_key(str(source_id), str(target_id), relation_type))
    return edge_keys


def _next_global_node_id(graph: nx.MultiDiGraph) -> str:
    """Allocate the next stable global node identifier."""
    max_index = 0
    for node_id in graph.nodes:
        if isinstance(node_id, str) and node_id.startswith("g"):
            suffix = node_id[1:]
            if suffix.isdigit():
                max_index = max(max_index, int(suffix))
    return f"g{max_index + 1}"
