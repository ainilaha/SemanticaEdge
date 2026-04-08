"""Structured schemas for pipeline artifacts."""

from .artifacts import (
    DocumentRecord,
    ExtractionResultRecord,
    LinkInferenceResultRecord,
    LinkRecord,
    SemanticUnitRecord,
    WikiPageRecord,
)
from .ontology import ALLOWED_RELATION_TYPES, ALLOWED_UNIT_TYPES

__all__ = [
    "ALLOWED_RELATION_TYPES",
    "ALLOWED_UNIT_TYPES",
    "DocumentRecord",
    "ExtractionResultRecord",
    "LinkInferenceResultRecord",
    "LinkRecord",
    "SemanticUnitRecord",
    "WikiPageRecord",
]
