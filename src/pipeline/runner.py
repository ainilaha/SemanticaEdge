"""Pipeline orchestration placeholders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.backends.base import LLMBackend
from src.schemas import DocumentRecord
from src.utils.files import ensure_directory, write_json
from src.utils.prompts import load_prompt


@dataclass(slots=True)
class PipelineRunner:
    """Coordinate prompt loading, backend execution, and artifact persistence."""

    backend: LLMBackend
    prompt_root: Path

    def run_document(self, document: DocumentRecord, output_root: Path) -> Path:
        """Run a placeholder extraction pass for a validated document."""
        backend_dir = ensure_directory(output_root / self.backend.name / document.document_id)
        prompt = load_prompt(self.prompt_root / "extract_units.md")
        self.backend.generate(prompt=prompt, output_dir=backend_dir)
        write_json(backend_dir / "document.json", document.model_dump())
        return backend_dir
