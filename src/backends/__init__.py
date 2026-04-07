"""Backend adapters for LLM providers."""

from .base import BackendResult, LLMBackend
from .gpt_backend import GPTBackend
from .qwen_backend import QwenBackend

__all__ = ["BackendResult", "LLMBackend", "GPTBackend", "QwenBackend"]
