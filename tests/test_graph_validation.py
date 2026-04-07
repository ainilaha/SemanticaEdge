"""Tests for semantic graph validation rules."""

import pytest

from src.graph import validate_document_graph
from src.schemas import DocumentRecord, LinkRecord, SemanticUnitRecord


def test_validate_document_graph_accepts_valid_link_references() -> None:
    document = DocumentRecord(
        document_id="doc-1",
        title="Valid",
        units=[
            SemanticUnitRecord(
                unit_id="u1",
                label="Unit One",
                description="First unit",
                source_span="span-1",
            ),
            SemanticUnitRecord(
                unit_id="u2",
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

    validate_document_graph(document)


def test_validate_document_graph_rejects_missing_unit_references() -> None:
    document = DocumentRecord(
        document_id="doc-2",
        title="Invalid",
        units=[
            SemanticUnitRecord(
                unit_id="u1",
                label="Unit One",
                description="First unit",
                source_span="span-1",
            )
        ],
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
