"""Validation helpers for semantic graph inputs and outputs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from src.schemas import ALLOWED_RELATION_TYPES, DocumentRecord


@dataclass(slots=True)
class GraphValidationReport:
    """Validation summary for one document graph."""

    unit_count: int
    link_count: int
    node_count: int
    edge_count: int
    relation_distribution: dict[str, int]
    unit_type_distribution: dict[str, int]
    graph_validation_passed: bool


def validate_document_graph(document: DocumentRecord) -> GraphValidationReport:
    """Validate unit uniqueness, link endpoints, and relation ontology membership."""
    seen_unit_ids: set[str] = set()
    duplicate_unit_ids: list[str] = []
    for unit in document.units:
        if unit.unit_id in seen_unit_ids:
            duplicate_unit_ids.append(unit.unit_id)
        seen_unit_ids.add(unit.unit_id)

    validation_errors: list[str] = []
    if duplicate_unit_ids:
        validation_errors.append(
            "duplicate unit_id values found: " + ", ".join(sorted(set(duplicate_unit_ids)))
        )

    relation_distribution = Counter(link.relation_type for link in document.links)
    unit_type_distribution = Counter(unit.unit_type for unit in document.units)

    for index, link in enumerate(document.links):
        if link.source_unit_id not in seen_unit_ids:
            validation_errors.append(
                f"link[{index}] source_unit_id={link.source_unit_id!r} does not reference a known unit"
            )
        if link.target_unit_id not in seen_unit_ids:
            validation_errors.append(
                f"link[{index}] target_unit_id={link.target_unit_id!r} does not reference a known unit"
            )
        if link.relation_type not in ALLOWED_RELATION_TYPES:
            validation_errors.append(
                f"link[{index}] relation_type={link.relation_type!r} is not in the allowed ontology"
            )

    if validation_errors:
        raise ValueError("Invalid graph references: " + "; ".join(validation_errors))

    return GraphValidationReport(
        unit_count=len(document.units),
        link_count=len(document.links),
        node_count=len(seen_unit_ids),
        edge_count=len(document.links),
        relation_distribution=dict(sorted(relation_distribution.items())),
        unit_type_distribution=dict(sorted(unit_type_distribution.items())),
        graph_validation_passed=True,
    )
