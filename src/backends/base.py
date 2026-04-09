"""Shared backend abstractions for model providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.schemas import ExtractionResultRecord, LinkInferenceResultRecord, SemanticUnitRecord

from .profiling import BackendCallProfiler


@dataclass(slots=True)
class BackendResult:
    """Container for backend-generated raw and structured outputs."""

    backend_name: str
    raw_text: str
    structured_payload: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class LLMBackend(ABC):
    """Interface implemented by concrete LLM backends."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.profiler: BackendCallProfiler | None = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the stable backend name used in outputs."""

    def set_profiler(self, profiler: BackendCallProfiler | None) -> None:
        """Attach or clear a run-scoped backend call profiler."""
        self.profiler = profiler

    @abstractmethod
    def generate(self, prompt: str, *, output_dir: Path) -> BackendResult:
        """Run a generic prompt and persist backend-specific artifacts."""

    @abstractmethod
    def extract_semantic_units(
        self,
        source_text: str,
        *,
        prompt: str,
        output_dir: Path,
    ) -> ExtractionResultRecord:
        """Extract validated semantic units from a source text."""

    @abstractmethod
    def infer_typed_links(
        self,
        source_text: str,
        units: list[SemanticUnitRecord],
        *,
        prompt: str,
        output_dir: Path,
    ) -> LinkInferenceResultRecord:
        """Infer validated typed links between semantic units."""
