"""Deterministic normalization helpers for near-schema backend outputs."""

from __future__ import annotations

import re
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

CANONICAL_TEXT_PREFIXES = (
    "when ",
    "if ",
    "while ",
    "because ",
    "although ",
    "the fact that ",
)
LEADING_DETERMINER_PATTERN = re.compile(r"\b(?:a|an|the)\b\s+", re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")
ING_VERB_PATTERN = re.compile(r"\b([a-z]+)ing\b")
CANONICAL_TEXT_VERB_REWRITES: dict[str, str] = {
    "enabling": "enables",
    "causing": "causes",
    "supporting": "supports",
    "defining": "defines",
    "describing": "describes",
    "requiring": "requires",
    "observing": "observes",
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
        raw_canonical_text = unit.get("canonical_text")
        if isinstance(raw_canonical_text, str):
            unit["canonical_text"] = _normalize_canonical_text(raw_canonical_text)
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


def _normalize_canonical_text(value: str) -> str:
    """Normalize canonical text into a short declarative form."""
    normalized = WHITESPACE_PATTERN.sub(" ", value.strip())
    lowered = normalized.lower()

    for prefix in CANONICAL_TEXT_PREFIXES:
        if lowered.startswith(prefix):
            normalized = normalized[len(prefix):].strip()
            lowered = normalized.lower()
            break

    normalized = LEADING_DETERMINER_PATTERN.sub("", normalized)
    normalized = _rewrite_common_gerund_verbs(normalized)
    normalized = _normalize_gerund_phrases(normalized)
    normalized = WHITESPACE_PATTERN.sub(" ", normalized).strip(" .,;:!?")
    return normalized


def _normalize_gerund_phrases(value: str) -> str:
    """Prefer simple present/base-like phrasing over gerund-led fragments."""
    tokens = value.split()
    if not tokens:
        return value

    first = tokens[0]
    match = ING_VERB_PATTERN.fullmatch(first.lower())
    if match is None:
        return value

    stem = match.group(1)
    if len(stem) >= 2 and stem[-1] == stem[-2]:
        stem = stem[:-1]
    if stem.endswith("at") or stem.endswith("iz"):
        stem = f"{stem}e"
    tokens[0] = stem
    return " ".join(tokens)


def _rewrite_common_gerund_verbs(value: str) -> str:
    """Rewrite common gerund relation verbs into short base-like forms."""
    tokens = value.split()
    rewritten = [CANONICAL_TEXT_VERB_REWRITES.get(token.lower(), token) for token in tokens]
    return " ".join(rewritten)
