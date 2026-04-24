"""Backend adapters for LLM providers."""

import os

from .base import BackendResult, LLMBackend
from .gpt_backend import GPTBackend
from .qwen_backend import QwenBackend


def build_backend(*, backend_name: str, config: object, model_name: str | None = None) -> LLMBackend:
    """Instantiate one configured backend from the flat project config object."""
    resolved_model_name = _resolve_model_name(
        backend_name=backend_name,
        config=config,
        explicit_model_name=model_name,
    )
    if backend_name == "qwen":
        return QwenBackend(
            model_name=resolved_model_name,
            api_key_env=config.api_key_env,
            base_url=config.base_url,
            temperature=config.temperature,
            max_retries=config.max_retries,
            timeout_seconds=config.timeout_seconds,
        )
    if backend_name == "gpt":
        return GPTBackend(
            model_name=resolved_model_name,
            temperature=config.temperature,
            max_retries=config.max_retries,
            timeout_seconds=config.timeout_seconds,
        )
    raise ValueError(f"Unsupported backend: {backend_name}")


def _resolve_model_name(*, backend_name: str, config: object, explicit_model_name: str | None = None) -> str | None:
    """Choose a backend-appropriate default model when the CLI overrides the config backend."""
    if explicit_model_name:
        return explicit_model_name

    configured_backend = getattr(config, "backend", None)
    configured_model_name = str(getattr(config, "model_name"))
    if backend_name == "qwen" and os.getenv("QWEN_MODEL"):
        return None
    if backend_name == "gpt" and os.getenv("OPENAI_MODEL"):
        return None
    if backend_name == configured_backend:
        return configured_model_name
    if backend_name == "gpt" and configured_backend == "qwen":
        return None
    if backend_name == "qwen" and configured_backend == "gpt":
        return "qwen-max"
    return configured_model_name


__all__ = ["BackendResult", "LLMBackend", "GPTBackend", "QwenBackend", "build_backend"]
