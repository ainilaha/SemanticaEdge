"""Validation helpers for semantic graph inputs and outputs."""

from __future__ import annotations

from src.schemas import DocumentRecord


def validate_document_graph(document: DocumentRecord) -> None:
    """Validate that every link references an existing semantic unit."""
    unit_ids = {unit.unit_id for unit in document.units}
    missing_references: list[str] = []

    for index, link in enumerate(document.links):
        if link.source_unit_id not in unit_ids:
            missing_references.append(
                f"link[{index}] source_unit_id={link.source_unit_id!r} does not reference a known unit"
            )
        if link.target_unit_id not in unit_ids:
            missing_references.append(
                f"link[{index}] target_unit_id={link.target_unit_id!r} does not reference a known unit"
            )

    if missing_references:
        raise ValueError("Invalid graph references: " + "; ".join(missing_references))
