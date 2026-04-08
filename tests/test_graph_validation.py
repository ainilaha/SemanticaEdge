"""Tests for semantic graph validation rules."""

import pytest
from pydantic import ValidationError

from src.graph import validate_document_graph
from src.schemas import DocumentRecord, LinkRecord, SemanticUnitRecord


def make_unit(unit_id: str) -> SemanticUnitRecord:
    return SemanticUnitRecord(
        unit_id=unit_id,
        unit_type="claim",
        canonical_text=f"Canonical {unit_id}",
        label=f"Unit {unit_id}",
        description=f"Description for {unit_id}",
        source_span=f"span-{unit_id}",
    )


def test_validate_document_graph_accepts_valid_link_references() -> None:
    document = DocumentRecord(
        document_id="doc-1",
        title="Valid",
        units=[make_unit("u1"), make_unit("u2")],
        links=[
            LinkRecord(
                source_unit_id="u1",
                target_unit_id="u2",
                relation_type="supports",
                evidence="Observed in source.",
            )
        ],
    )

    report = validate_document_graph(document)

    assert report.graph_validation_passed is True
    assert report.node_count == 2
    assert report.edge_count == 1
    assert report.relation_distribution == {"supports": 1}
    assert report.unit_type_distribution == {"claim": 2}


def test_validate_document_graph_rejects_missing_unit_references() -> None:
    document = DocumentRecord(
        document_id="doc-2",
        title="Invalid",
        units=[make_unit("u1")],
        links=[
            LinkRecord(
                source_unit_id="u1",
                target_unit_id="missing",
                relation_type="supports",
                evidence="Observed in source.",
            )
        ],
    )

    with pytest.raises(ValueError, match="target_unit_id"):
        validate_document_graph(document)


def test_validate_document_graph_rejects_duplicate_unit_ids() -> None:
    document = DocumentRecord(
        document_id="doc-3",
        title="Duplicates",
        units=[make_unit("u1"), make_unit("u1")],
        links=[],
    )

    with pytest.raises(ValueError, match="duplicate unit_id"):
        validate_document_graph(document)


def test_link_record_rejects_invalid_relation_type() -> None:
    with pytest.raises(ValidationError, match="relation_type"):
        LinkRecord(
            source_unit_id="u1",
            target_unit_id="u2",
            relation_type="invalid_relation",
            evidence="Observed in source.",
        )


def test_semantic_unit_record_rejects_invalid_unit_type() -> None:
    with pytest.raises(ValidationError, match="unit_type"):
        SemanticUnitRecord(
            unit_id="u1",
            unit_type="invalid_type",
            canonical_text="Canonical",
            label="Unit",
            description="Description",
            source_span="span-1",
        )
