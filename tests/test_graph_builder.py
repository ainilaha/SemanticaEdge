"""Tests for semantic graph construction."""

from src.graph import build_semantic_graph
from src.schemas import DocumentRecord, LinkRecord, SemanticUnitRecord


def test_build_semantic_graph_creates_nodes_and_edges() -> None:
    document = DocumentRecord(
        document_id="doc-1",
        title="Test Document",
        units=[
            SemanticUnitRecord(
                unit_id="u1",
                unit_type="claim",
                canonical_text="Unit One canonical",
                label="Unit One",
                description="First unit",
                source_span="span-1",
            ),
            SemanticUnitRecord(
                unit_id="u2",
                unit_type="concept",
                canonical_text="Unit Two canonical",
                label="Unit Two",
                description="Second unit",
                source_span="span-2",
            ),
        ],
        links=[
            LinkRecord(
                source_unit_id="u1",
                target_unit_id="u2",
                relation_type="supports",
                evidence="Observed in source.",
            )
        ],
    )

    graph = build_semantic_graph(document)

    assert graph.has_node("u1")
    assert graph.nodes["u1"]["unit_type"] == "claim"
    assert graph.has_edge("u1", "u2")
