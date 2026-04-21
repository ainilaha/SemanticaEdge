"""Tests for deterministic global graph reuse."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx
from networkx.readwrite import json_graph

from src.graph.builder import build_semantic_graph
from src.graph.global_graph import merge_into_global_graph
from src.schemas import DocumentRecord, LinkRecord, SemanticUnitRecord
from src.utils.output_paths import resolve_run_namespace
from src.utils.files import write_json


def make_document(document_id: str, first_text: str, second_text: str) -> DocumentRecord:
    return DocumentRecord(
        document_id=document_id,
        title=document_id,
        units=[
            SemanticUnitRecord(
                unit_id="u1",
                unit_type="claim",
                canonical_text=first_text,
                label="First",
                description="First desc",
                source_span="s1",
            ),
            SemanticUnitRecord(
                unit_id="u2",
                unit_type="observation",
                canonical_text=second_text,
                label="Second",
                description="Second desc",
                source_span="s2",
            ),
        ],
        links=[
            LinkRecord(
                source_unit_id="u1",
                target_unit_id="u2",
                relation_type="supports",
                evidence="e1",
            )
        ],
    )


def test_global_graph_reuses_nodes_with_normalized_canonical_text() -> None:
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        doc1 = make_document("d1", "Alpha...", "Beta")
        doc2 = make_document("d2", "  alpha \n\t ", "Gamma")

        first_result = merge_into_global_graph(root, "qwen", build_semantic_graph(doc1))
        second_result = merge_into_global_graph(root, "qwen", build_semantic_graph(doc2))

        assert first_result.new_nodes_added == 2
        assert first_result.reused_nodes == 0
        assert second_result.new_nodes_added == 1
        assert second_result.reused_nodes == 1
        assert second_result.new_edges_added == 1
        assert second_result.total_nodes == 3
        assert second_result.total_edges == 2
        assert second_result.new_canonical_nodes == 1
        assert second_result.reused_canonical_nodes == 1
        assert second_result.new_canonical_edges == 1
        assert second_result.new_provenance_records == 1
        assert second_result.canonical_total_nodes == 3
        assert second_result.canonical_total_edges == 2
        assert second_result.debug_records[0]["normalized_canonical_text"] == "alpha"
        assert second_result.debug_records[0]["matched_global_node_id"] == "g1"
        assert second_result.debug_records[0]["node_action"] == "reused"
        assert second_result.debug_records[1]["matched_global_node_id"] is None
        assert second_result.debug_records[1]["node_action"] == "newly_added"


def test_canonical_substrate_deduplicates_semantic_edges_but_keeps_provenance() -> None:
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        doc1 = make_document("d1", "Alpha", "Beta")
        doc2 = make_document("d2", "alpha", "beta")

        first_result = merge_into_global_graph(root, "qwen", build_semantic_graph(doc1))
        second_result = merge_into_global_graph(root, "qwen", build_semantic_graph(doc2))

        assert first_result.new_canonical_edges == 1
        assert second_result.new_canonical_edges == 0
        assert second_result.new_provenance_records == 1
        assert second_result.canonical_total_edges == 1
        assert second_result.total_edges == 2

        canonical_payload = json.loads((root / "qwen" / "global_canonical_graph.json").read_text(encoding="utf-8"))
        provenance_payload = json.loads((root / "qwen" / "global_provenance.json").read_text(encoding="utf-8"))

        assert len(canonical_payload["links"]) == 1
        assert len(provenance_payload["records"]) == 2


def test_canonical_substrate_reuses_safe_semantic_variants() -> None:
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        doc1 = make_document("d1", "graph supports better downstream interpretation", "Beta")
        doc2 = make_document("d2", "graph supports interpretation", "Beta")

        first_result = merge_into_global_graph(root, "qwen", build_semantic_graph(doc1))
        second_result = merge_into_global_graph(root, "qwen", build_semantic_graph(doc2))

        assert first_result.new_canonical_nodes == 2
        assert second_result.new_canonical_nodes == 0
        assert second_result.reused_canonical_nodes == 2
        assert second_result.canonical_total_nodes == 2


def test_weak_canonicalization_reuses_less_than_full_mode() -> None:
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        doc1 = make_document("d1", "graph supports better downstream interpretation", "Beta")
        doc2 = make_document("d2", "graph supports interpretation", "Beta")

        first_result = merge_into_global_graph(
            root,
            resolve_run_namespace(
                backend="qwen",
                merge_mode="canonical",
                canonicalization_mode="weak",
            ),
            build_semantic_graph(doc1),
            canonicalization_mode="weak",
        )
        second_result = merge_into_global_graph(
            root,
            resolve_run_namespace(
                backend="qwen",
                merge_mode="canonical",
                canonicalization_mode="weak",
            ),
            build_semantic_graph(doc2),
            canonicalization_mode="weak",
        )

        assert first_result.new_canonical_nodes == 2
        assert second_result.new_canonical_nodes == 1
        assert second_result.reused_canonical_nodes == 1
        assert second_result.canonical_total_nodes == 3


def test_canonical_consolidation_remaps_existing_duplicates_and_provenance() -> None:
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        backend_root = root / "qwen"
        backend_root.mkdir(parents=True, exist_ok=True)

        canonical_graph = nx.MultiDiGraph()
        canonical_graph.add_node("g1", canonical_text="graph supports better downstream interpretation", canonical_key="g1")
        canonical_graph.add_node("g2", canonical_text="graph supports interpretation", canonical_key="g2")
        canonical_graph.add_edge("g1", "g2", key="supports", relation_type="supports")
        write_json(backend_root / "global_canonical_graph.json", json_graph.node_link_data(canonical_graph))
        write_json(
            backend_root / "global_provenance.json",
            {
                "records": [
                    {
                        "provenance_id": "p1",
                        "document_id": "seed",
                        "document_source_unit_id": "u1",
                        "document_target_unit_id": "u2",
                        "canonical_source_node_id": "g1",
                        "canonical_target_node_id": "g2",
                        "relation_type": "supports",
                        "evidence": "seed",
                    }
                ]
            },
        )

        doc = make_document("d3", "graph supports interpretation", "Beta")
        merge_into_global_graph(root, "qwen", build_semantic_graph(doc))

        canonical_payload = json.loads((backend_root / "global_canonical_graph.json").read_text(encoding="utf-8"))
        provenance_payload = json.loads((backend_root / "global_provenance.json").read_text(encoding="utf-8"))
        debug_payload = json.loads((backend_root / "global_canonical_consolidation_debug.json").read_text(encoding="utf-8"))

        assert len(canonical_payload["nodes"]) == 2
        assert any(record["old_canonical_node_id"] == "g1" for record in debug_payload["records"])
        assert provenance_payload["records"][0]["canonical_source_node_id"] == "g2"
