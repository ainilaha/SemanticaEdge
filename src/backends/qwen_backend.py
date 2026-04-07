"""Qwen backend placeholder implementation."""

from __future__ import annotations

import json
from pathlib import Path

from .base import BackendResult, LLMBackend


class QwenBackend(LLMBackend):
    """Placeholder Qwen backend implementation."""

    @property
    def name(self) -> str:
        return "qwen"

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
