"""Tests for deterministic global graph reuse."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.graph.builder import build_semantic_graph
from src.graph.global_graph import merge_into_global_graph
from src.schemas import DocumentRecord, LinkRecord, SemanticUnitRecord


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
