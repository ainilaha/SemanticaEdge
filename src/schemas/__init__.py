"""Structured schemas for pipeline artifacts."""

from .artifacts import (
    DocumentRecord,
    ExtractionResultRecord,
    LinkInferenceResultRecord,
    LinkRecord,
    SemanticUnitRecord,
    WikiPageRecord,
)
from .normalization import (
    RELATION_TYPE_NORMALIZATION,
    UNIT_TYPE_NORMALIZATION,
    normalize_payload_for_schema,
)
from .ontology import ALLOWED_RELATION_TYPES, ALLOWED_UNIT_TYPES

__all__ = [
    "ALLOWED_RELATION_TYPES",
    "ALLOWED_UNIT_TYPES",
    "DocumentRecord",
    "ExtractionResultRecord",
    "LinkInferenceResultRecord",
    "LinkRecord",
    "RELATION_TYPE_NORMALIZATION",
    "SemanticUnitRecord",
    "UNIT_TYPE_NORMALIZATION",
    "WikiPageRecord",
    "normalize_payload_for_schema",
]
