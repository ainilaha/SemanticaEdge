"""Linking stage orchestration for typed-link inference and remapping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from src.backends.base import LLMBackend
from src.document_graph import remap_link_unit_ids
from src.schemas import LinkInferenceResultRecord, LinkRecord, SemanticUnitRecord

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "by",
    "can",
    "for",
    "from",
    "if",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "when",
    "while",
    "with",
}
ASSOCIATION_CUES = {
    "associated",
    "association",
    "connected",
    "connection",
    "corresponds",
    "correspond",
    "linked",
    "link",
    "related",
    "relationship",
}
TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")


@dataclass(slots=True)
class LinkingStageResult:
    """Completed linking stage with link endpoints aligned to kept unit IDs."""

    links: LinkInferenceResultRecord


def run_linking_stage(
    backend: LLMBackend,
    *,
    source_text: str,
    units: list[SemanticUnitRecord],
    prompt: str,
    output_dir: Path,
    unit_id_mapping: dict[str, str],
) -> LinkingStageResult:
    """Run link inference and remap endpoints after within-document deduplication."""
    links = backend.infer_typed_links(
        source_text,
        units,
        prompt=prompt,
        output_dir=output_dir,
    )
    links = remap_link_unit_ids(links, unit_id_mapping)
    if backend.name in {"qwen", "gpt"}:
        links = _filter_weak_related_to_links(links, units)
    return LinkingStageResult(links=links)


def _filter_weak_related_to_links(
    links_result: LinkInferenceResultRecord,
    units: list[SemanticUnitRecord],
) -> LinkInferenceResultRecord:
    """Drop weak `related_to` edges that only reflect topical co-occurrence."""
    units_by_id = {unit.unit_id: unit for unit in units}
    filtered_links: list[LinkRecord] = []
    for link in links_result.links:
        if link.relation_type != "related_to":
            filtered_links.append(link)
            continue
        source_unit = units_by_id.get(link.source_unit_id)
        target_unit = units_by_id.get(link.target_unit_id)
        if source_unit is None or target_unit is None:
            continue
        if _has_strong_association(source_unit, target_unit, link.evidence):
            filtered_links.append(link)
    return LinkInferenceResultRecord(links=filtered_links)


def _has_strong_association(source_unit: SemanticUnitRecord, target_unit: SemanticUnitRecord, evidence: str) -> bool:
    """Keep `related_to` only when there is explicit associational evidence."""
    evidence_tokens = _content_tokens(evidence)
    if ASSOCIATION_CUES.intersection(evidence_tokens):
        return True

    source_tokens = _content_tokens(source_unit.canonical_text)
    target_tokens = _content_tokens(target_unit.canonical_text)
    shared_tokens = source_tokens.intersection(target_tokens)
    return len(shared_tokens) >= 2 and bool(ASSOCIATION_CUES.intersection(evidence_tokens.union(shared_tokens)))


def _content_tokens(value: str) -> set[str]:
    """Extract content-bearing tokens for conservative overlap checks."""
    return {
        token
        for token in TOKEN_PATTERN.findall(value.lower())
        if token not in STOPWORDS and len(token) > 2
    }
