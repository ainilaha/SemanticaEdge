"""Structured schemas for pipeline artifacts."""

from .artifacts import (
    DocumentRecord,
    ExtractionResultRecord,
    LinkInferenceResultRecord,
    LinkRecord,
    SemanticUnitRecord,
    WikiPageRecord,
)

__all__ = [
    "DocumentRecord",
    "ExtractionResultRecord",
    "LinkInferenceResultRecord",
    "LinkRecord",
    "SemanticUnitRecord",
    "WikiPageRecord",
]
