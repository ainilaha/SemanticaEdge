"""GPT backend implementation using the official OpenAI client."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.utils.files import ensure_directory, write_json

from .base import BackendResult
from .qwen_backend import QwenBackend

if TYPE_CHECKING:
    from openai import OpenAI

LOGGER = logging.getLogger(__name__)
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_GPT_MODEL = "gpt-5.2"


class GPTBackend(QwenBackend):
    """GPT backend that mirrors Qwen JSON behavior through the OpenAI SDK."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        max_retries: int = 2,
        timeout_seconds: int = 180,
    ) -> None:
        resolved_model_name = model_name or os.getenv("OPENAI_MODEL") or DEFAULT_GPT_MODEL
        super().__init__(
            model_name=resolved_model_name,
            api_key_env="OPENAI_API_KEY",
            base_url=DEFAULT_OPENAI_BASE_URL,
            temperature=temperature,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
        )
        self.max_tokens = max_tokens

    @property
    def name(self) -> str:
        return "gpt"

    def generate(self, prompt: str, *, output_dir: Path) -> BackendResult:
        """Run a generic JSON-only prompt against GPT and persist raw artifacts."""
        payload = self._post_chat_completion(
            messages=[
                {"role": "system", "content": "Return JSON only."},
                {"role": "user", "content": prompt},
            ],
            output_path=output_dir / "response_raw.json",
            stage="other",
        )
        content = self._extract_message_content(payload)
        result = BackendResult(
            backend_name=self.name,
            raw_text=content,
            structured_payload=self._safe_json_object(content),
            metadata={"model": self.model_name},
        )
        write_json(output_dir / "response.json", result.structured_payload)
        return result

    def _post_chat_completion(
        self,
        *,
        messages: list[dict[str, str]],
        output_path: Path,
        stage: str,
        repair_count: int = 0,
    ) -> dict[str, Any]:
        """Call the OpenAI chat completion endpoint and persist the raw response JSON."""
        client = self._build_client()
        ensure_directory(output_path.parent)
        prompt_text = self._messages_to_text(messages)
        started_at = time.perf_counter()

        request_kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        if self.max_tokens is not None:
            request_kwargs["max_tokens"] = self.max_tokens

        try:
            completion = client.chat.completions.create(**request_kwargs)
        except Exception as exc:
            if self.profiler is not None:
                self.profiler.record(
                    stage=stage,
                    backend=self.name,
                    prompt_text=prompt_text,
                    response_text="",
                    latency_sec=time.perf_counter() - started_at,
                    success=False,
                    repair_count=repair_count,
                    error=str(exc),
                )
            self._raise_api_error(exc)

        payload = completion.model_dump(mode="json")
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if self.profiler is not None:
            self.profiler.record(
                stage=stage,
                backend=self.name,
                prompt_text=prompt_text,
                response_text=self._extract_message_content(payload),
                latency_sec=time.perf_counter() - started_at,
                success=True,
                repair_count=repair_count,
            )
        LOGGER.info("Completed GPT request for %s", self.model_name)
        return payload

    def _build_client(self) -> OpenAI:
        """Create the default OpenAI client using `OPENAI_API_KEY`."""
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The `openai` package is required for the GPT backend. Install it with `pip install -r requirements.txt`."
            ) from exc

        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("Missing required environment variable: OPENAI_API_KEY")

        return OpenAI(timeout=self.timeout_seconds, max_retries=0)

    def _raise_api_error(self, exc: Exception) -> None:
        """Translate OpenAI SDK errors into actionable runtime errors."""
        try:
            from openai import APIConnectionError, APIStatusError, APITimeoutError
        except ImportError:
            APIConnectionError = None  # type: ignore[assignment]
            APIStatusError = None  # type: ignore[assignment]
            APITimeoutError = None  # type: ignore[assignment]

        if APITimeoutError is not None and isinstance(exc, APITimeoutError):
            raise RuntimeError(
                f"GPT API request timed out after {self.timeout_seconds} seconds. "
                "Increase the configured timeout and rerun the batch."
            ) from exc

        if APIConnectionError is not None and isinstance(exc, APIConnectionError):
            raise RuntimeError(f"GPT API connection failed: {exc}") from exc

        if APIStatusError is not None and isinstance(exc, APIStatusError):
            detail = exc.response.text if exc.response is not None else str(exc)
            if exc.status_code == 401:
                raise RuntimeError("GPT API returned 401 Unauthorized. Check OPENAI_API_KEY.") from exc
            raise RuntimeError(f"GPT API request failed with status {exc.status_code}: {detail}") from exc

        raise RuntimeError(f"GPT API request failed: {exc}") from exc
