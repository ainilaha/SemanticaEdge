"""Extraction stage orchestration for backend extraction and debug artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.backends.base import LLMBackend
from src.pipeline.extraction_consistency import stabilize_extraction_units
from src.schemas import ExtractionResultRecord
from src.utils.files import write_json


@dataclass(slots=True)
class ExtractionStageResult:
    """Completed extraction stage with stabilized units and debug metadata."""

    extraction: ExtractionResultRecord
    unit_id_mapping: dict[str, str]
    debug_payload: dict[str, Any] | None


def run_extraction_stage(
    backend: LLMBackend,
    *,
    source_text: str,
    prompt: str,
    output_dir: Path,
) -> ExtractionStageResult:
    """Run extraction, then apply deterministic within-document stabilization."""
    extraction = backend.extract_semantic_units(
        source_text,
        prompt=prompt,
        output_dir=output_dir,
    )
    if backend.name != "qwen":
        return ExtractionStageResult(
            extraction=extraction,
            unit_id_mapping={unit.unit_id: unit.unit_id for unit in extraction.units},
            debug_payload=None,
        )

    consistency_result = stabilize_extraction_units(extraction)
    debug_payload = {
        "unit_id_mapping": consistency_result.unit_id_mapping,
        "units": consistency_result.debug_records,
    }
    write_json(output_dir / "extraction_consistency_debug.json", debug_payload)
    return ExtractionStageResult(
        extraction=consistency_result.extraction,
        unit_id_mapping=consistency_result.unit_id_mapping,
        debug_payload=debug_payload,
    )
