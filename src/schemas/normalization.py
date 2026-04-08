"""Deterministic normalization helpers for near-schema backend outputs."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .artifacts import ExtractionResultRecord, LinkInferenceResultRecord

RELATION_TYPE_NORMALIZATION: dict[str, str] = {
    "produces": "causes",
    "facilitates": "enables",
    "associated_with": "related_to",
}

UNIT_TYPE_NORMALIZATION: dict[str, str] = {
    "requirement": "concept",
    "process": "method",
    "result": "observation",
    "hypothesis": "claim",
}


def normalize_payload_for_schema(payload: Any, schema_type: type[Any]) -> Any:
    """Normalize near-schema labels for a known response schema."""
    normalized = deepcopy(payload)
    if schema_type is ExtractionResultRecord:
        return _normalize_units_payload(normalized)
    if schema_type is LinkInferenceResultRecord:
        return _normalize_links_payload(normalized)
    return normalized


def _normalize_units_payload(payload: Any) -> Any:
    """Normalize extraction payload fields in place."""
    if not isinstance(payload, dict):
        return payload
    units = payload.get("units")
    if not isinstance(units, list):
        return payload

    for unit in units:
        if not isinstance(unit, dict):
            continue
        raw_unit_type = unit.get("unit_type")
        if isinstance(raw_unit_type, str):
            unit["unit_type"] = _normalize_unit_type(raw_unit_type)
    return payload


def _normalize_links_payload(payload: Any) -> Any:
    """Normalize link payload fields in place."""
    if not isinstance(payload, dict):
        return payload
    links = payload.get("links")
    if not isinstance(links, list):
        return payload

    for link in links:
        if not isinstance(link, dict):
            continue
        raw_relation_type = link.get("relation_type")
        if isinstance(raw_relation_type, str):
            link["relation_type"] = _normalize_relation_type(raw_relation_type)
    return payload


def _normalize_relation_type(value: str) -> str:
    """Normalize relation labels into the controlled ontology when possible."""
    canonical = _normalize_token(value)
    return RELATION_TYPE_NORMALIZATION.get(canonical, canonical)


def _normalize_unit_type(value: str) -> str:
    """Normalize unit-type labels into the controlled ontology when possible."""
    canonical = _normalize_token(value)
    return UNIT_TYPE_NORMALIZATION.get(canonical, canonical)


def _normalize_token(value: str) -> str:
    """Convert free-form labels into stable ontology tokens."""
    return value.strip().lower().replace("-", "_").replace(" ", "_")
