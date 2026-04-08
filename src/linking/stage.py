"""Linking stage orchestration for typed-link inference and remapping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.backends.base import LLMBackend
from src.document_graph import remap_link_unit_ids
from src.schemas import LinkInferenceResultRecord, SemanticUnitRecord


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
    return LinkingStageResult(links=remap_link_unit_ids(links, unit_id_mapping))
