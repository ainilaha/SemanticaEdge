"""GPT backend placeholder implementation."""

from __future__ import annotations

import json
from pathlib import Path

from src.schemas import ExtractionResultRecord, LinkInferenceResultRecord, SemanticUnitRecord

from .base import BackendResult, LLMBackend


class GPTBackend(LLMBackend):
    """Placeholder GPT backend implementation used for tests and scaffolding."""

    @property
    def name(self) -> str:
        return "gpt"

    def generate(self, prompt: str, *, output_dir: Path) -> BackendResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        result = BackendResult(
            backend_name=self.name,
            raw_text="",
            structured_payload={"status": "placeholder", "provider": self.name},
            metadata={"model": self.model_name},
        )
        (output_dir / "response.json").write_text(
            json.dumps(result.structured_payload, indent=2),
            encoding="utf-8",
        )
        return result

    def extract_semantic_units(
        self,
        source_text: str,
        *,
        prompt: str,
        output_dir: Path,
    ) -> ExtractionResultRecord:
        """Return an empty validated extraction result for placeholder flows."""
        self.generate(prompt=prompt, output_dir=output_dir)
        return ExtractionResultRecord(units=[])

    def infer_typed_links(
        self,
        source_text: str,
        units: list[SemanticUnitRecord],
        *,
        prompt: str,
        output_dir: Path,
    ) -> LinkInferenceResultRecord:
        """Return an empty validated link result for placeholder flows."""
        self.generate(prompt=prompt, output_dir=output_dir)
        return LinkInferenceResultRecord(links=[])
