"""Shared backend abstractions for model providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the stable backend name used in outputs."""

    @abstractmethod
    def generate(self, prompt: str, *, output_dir: Path) -> BackendResult:
        """Run inference for a prompt and persist backend-specific artifacts."""
