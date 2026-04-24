"""Qwen backend implementation using the official OpenAI-compatible DashScope client."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import BaseModel, ValidationError

from src.schemas import (
    ExtractionResultRecord,
    LinkInferenceResultRecord,
    SemanticUnitRecord,
    normalize_payload_for_schema,
)
from src.utils.files import ensure_directory, write_json

from .base import BackendResult, LLMBackend

if TYPE_CHECKING:
    from openai import OpenAI

LOGGER = logging.getLogger(__name__)
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_QWEN_MODEL = "qwen-max"
T = TypeVar("T", bound=BaseModel)


class QwenBackend(LLMBackend):
    """Qwen backend that performs JSON-only extraction and link inference."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        api_key_env: str = "DASHSCOPE_API_KEY",
        base_url: str = DEFAULT_BASE_URL,
        temperature: float = 0.0,
        max_retries: int = 2,
        timeout_seconds: int = 180,
    ) -> None:
        resolved_model_name = model_name or os.getenv("QWEN_MODEL") or DEFAULT_QWEN_MODEL
        super().__init__(model_name=resolved_model_name)
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_retries = max(0, max_retries)
        self.timeout_seconds = timeout_seconds

    @property
    def name(self) -> str:
        return "qwen"

    def generate(self, prompt: str, *, output_dir: Path) -> BackendResult:
        """Run a generic JSON-only prompt against Qwen and persist raw artifacts."""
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
            metadata={"model": self.model_name, "base_url": self.base_url},
        )
        write_json(output_dir / "response.json", result.structured_payload)
        return result

    def extract_semantic_units(
        self,
        source_text: str,
        *,
        prompt: str,
        output_dir: Path,
    ) -> ExtractionResultRecord:
        """Extract semantic units from input text and validate the JSON response."""
        schema = ExtractionResultRecord.model_json_schema()
        content = self._run_json_operation(
            operation_name="extract_units",
            system_prompt=prompt,
            user_payload={"source_text": source_text, "task": "Extract semantic units in JSON."},
            schema=schema,
            output_dir=output_dir,
            stage="extraction",
        )
        result = self._validate_model_output(
            content,
            ExtractionResultRecord,
            repair_output_path=output_dir / "units_repaired_raw.json",
            normalized_output_path=output_dir / "units_normalized_debug.json",
        )
        write_json(output_dir / "units.json", result.model_dump())
        return result

    def infer_typed_links(
        self,
        source_text: str,
        units: list[SemanticUnitRecord],
        *,
        prompt: str,
        output_dir: Path,
    ) -> LinkInferenceResultRecord:
        """Infer typed links between validated semantic units."""
        schema = LinkInferenceResultRecord.model_json_schema()
        content = self._run_json_operation(
            operation_name="infer_links",
            system_prompt=prompt,
            user_payload={
                "source_text": source_text,
                "units": [unit.model_dump() for unit in units],
                "task": "Infer typed links in JSON.",
            },
            schema=schema,
            output_dir=output_dir,
            stage="linking",
        )
        result = self._validate_model_output(
            content,
            LinkInferenceResultRecord,
            repair_output_path=output_dir / "links_repaired_raw.json",
            normalized_output_path=output_dir / "links_normalized_debug.json",
        )
        write_json(output_dir / "links.json", result.model_dump())
        return result

    def _run_json_operation(
        self,
        *,
        operation_name: str,
        system_prompt: str,
        user_payload: dict[str, Any],
        schema: dict[str, Any],
        output_dir: Path,
        stage: str,
    ) -> str:
        """Execute one JSON-only operation and return the assistant content string."""
        payload = self._post_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"{system_prompt}\n\n"
                        "You must respond with JSON only. "
                        "Do not include markdown fences, commentary, or prose."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "instruction": "Return JSON only.",
                            "schema": schema,
                            "input": user_payload,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            output_path=output_dir / f"{operation_name}_raw.json",
            stage=stage,
        )
        return self._extract_message_content(payload)

    def _post_chat_completion(
        self,
        *,
        messages: list[dict[str, str]],
        output_path: Path,
        stage: str,
        repair_count: int = 0,
    ) -> dict[str, Any]:
        """Call the Qwen chat completion endpoint and persist the raw response JSON."""
        client = self._build_client()
        ensure_directory(output_path.parent)
        prompt_text = self._messages_to_text(messages)
        started_at = time.perf_counter()

        try:
            completion = client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                response_format={"type": "json_object"},
            )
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
        LOGGER.info("Completed Qwen request for %s via %s", self.model_name, self.base_url)
        return payload

    def _build_client(self) -> OpenAI:
        """Create the official OpenAI-compatible DashScope client."""
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The `openai` package is required for the Qwen backend. Install it with `pip install -r requirements.txt`."
            ) from exc

        api_key = os.getenv(self.api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing required environment variable: {self.api_key_env}")

        return OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            timeout=self.timeout_seconds,
            max_retries=0,
        )

    def _raise_api_error(self, exc: Exception) -> None:
        """Translate SDK errors into actionable runtime errors."""
        try:
            from openai import APIStatusError, APITimeoutError
        except ImportError:
            APIStatusError = None  # type: ignore[assignment]
            APITimeoutError = None  # type: ignore[assignment]

        if APITimeoutError is not None and isinstance(exc, APITimeoutError):
            raise RuntimeError(
                f"Qwen API request timed out after {self.timeout_seconds} seconds. "
                "Increase DASHSCOPE_TIMEOUT_SECONDS or rerun the batch."
            ) from exc

        if APIStatusError is not None and isinstance(exc, APIStatusError):
            detail = exc.response.text if exc.response is not None else str(exc)
            if exc.status_code == 401:
                raise RuntimeError(
                    "Qwen API returned 401 Unauthorized. Check that DASHSCOPE_API_KEY is valid "
                    f"for the selected region endpoint ({self.base_url})."
                ) from exc
            raise RuntimeError(f"Qwen API request failed with status {exc.status_code}: {detail}") from exc

        raise RuntimeError(f"Qwen API request failed: {exc}") from exc

    def _extract_message_content(self, payload: dict[str, Any]) -> str:
        """Extract the primary assistant message content from a chat response."""
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Qwen response did not contain a chat completion message.") from exc

        if not isinstance(content, str):
            raise RuntimeError("Qwen response content was not a string.")
        return content

    def _validate_model_output(
        self,
        content: str,
        schema_type: type[T],
        repair_output_path: Path | None,
        normalized_output_path: Path | None,
    ) -> T:
        """Normalize near-schema outputs before validation, then repair only invalid fields if needed."""
        attempts = 0
        current_content = content

        while True:
            try:
                payload = json.loads(current_content)
            except json.JSONDecodeError:
                if repair_output_path is None or attempts >= self.max_retries:
                    raise
                current_content = self._repair_json_content(current_content, repair_output_path)
                attempts += 1
                continue

            normalized_payload = normalize_payload_for_schema(payload, schema_type)
            if normalized_output_path is not None:
                write_json(normalized_output_path, normalized_payload if isinstance(normalized_payload, dict) else {"payload": normalized_payload})

            try:
                return schema_type.model_validate(normalized_payload)
            except ValidationError as exc:
                if repair_output_path is None or attempts >= self.max_retries:
                    raise
                current_content = self._repair_invalid_fields(
                    payload=normalized_payload,
                    schema_type=schema_type,
                    validation_error=exc,
                    output_path=repair_output_path,
                )
                attempts += 1

    def _repair_json_content(self, malformed_content: str, output_path: Path) -> str:
        """Attempt one JSON repair call using the same backend endpoint."""
        payload = self._post_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Repair the user-provided content into valid JSON only. "
                        "Do not change field meanings. Return JSON only."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "instruction": "Repair this malformed JSON and return JSON only.",
                            "malformed_json": malformed_content,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            output_path=output_path,
            stage="repair",
            repair_count=1,
        )
        return self._extract_message_content(payload)

    def _repair_invalid_fields(
        self,
        *,
        payload: Any,
        schema_type: type[T],
        validation_error: ValidationError,
        output_path: Path,
    ) -> str:
        """Request a targeted rewrite for fields that remain invalid after normalization."""
        invalid_fields = [
            {
                "path": ".".join(str(part) for part in error["loc"]),
                "message": error["msg"],
            }
            for error in validation_error.errors()
        ]
        schema_name = schema_type.__name__
        repair_payload = self._post_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Rewrite only the invalid fields so the payload matches the allowed schema. "
                        "Preserve all valid fields exactly. Return JSON only."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "instruction": "Rewrite only invalid fields into the allowed schema.",
                            "schema_name": schema_name,
                            "invalid_fields": invalid_fields,
                            "current_payload": payload,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            output_path=output_path,
            stage="repair",
            repair_count=1,
        )
        return self._extract_message_content(repair_payload)

    @staticmethod
    def _messages_to_text(messages: list[dict[str, str]]) -> str:
        """Convert one chat request into a single text block for profiling estimates."""
        return "\n".join(
            f"{message.get('role', 'unknown')}: {message.get('content', '')}"
            for message in messages
        )

    @staticmethod
    def _safe_json_object(content: str) -> dict[str, Any]:
        """Best-effort decode of generic JSON content into an object payload."""
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            payload = {"raw_text": content}
        return payload if isinstance(payload, dict) else {"payload": payload}
