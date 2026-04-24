"""Tests for GPT backend behavior without live API calls."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from src.backends import build_backend
from src.backends.gpt_backend import GPTBackend
from src.schemas import ExtractionResultRecord, LinkInferenceResultRecord


class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = _FakeMessage(content)


class _FakeCompletion:
    def __init__(self, content: str) -> None:
        self.choices = [_FakeChoice(content)]

    def model_dump(self, mode: str = "json") -> dict[str, object]:
        return {
            "choices": [
                {
                    "message": {
                        "content": self.choices[0].message.content,
                    }
                }
            ]
        }


class _FakeClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.chat = self
        self.completions = self

    def create(self, **_: object) -> _FakeCompletion:
        if not self._responses:
            raise AssertionError("No fake responses remaining.")
        return _FakeCompletion(self._responses.pop(0))


def test_gpt_backend_uses_default_model(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    backend = GPTBackend()

    assert backend.model_name == "gpt-5.2"


def test_gpt_backend_uses_openai_model_env(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "gpt-env-model")

    backend = GPTBackend()

    assert backend.model_name == "gpt-env-model"


def test_gpt_backend_explicit_model_wins_over_env(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "gpt-env-model")

    backend = GPTBackend(model_name="gpt-explicit-model")

    assert backend.model_name == "gpt-explicit-model"


def test_build_backend_allows_openai_model_env_with_qwen_default_config(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "gpt-env-model")
    config = SimpleNamespace(
        backend="qwen",
        model_name="qwen-max",
        temperature=0.0,
        max_retries=2,
        timeout_seconds=180,
        api_key_env="DASHSCOPE_API_KEY",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    backend = build_backend(backend_name="gpt", config=config)

    assert backend.model_name == "gpt-env-model"


def test_build_backend_openai_model_env_wins_over_gpt_config(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "gpt-env-model")
    config = SimpleNamespace(
        backend="gpt",
        model_name="gpt-config-model",
        temperature=0.0,
        max_retries=2,
        timeout_seconds=180,
        api_key_env="DASHSCOPE_API_KEY",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    backend = build_backend(backend_name="gpt", config=config)

    assert backend.model_name == "gpt-env-model"


def test_build_backend_explicit_model_wins_over_openai_model_env(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "gpt-env-model")
    config = SimpleNamespace(
        backend="qwen",
        model_name="qwen-max",
        temperature=0.0,
        max_retries=2,
        timeout_seconds=180,
        api_key_env="DASHSCOPE_API_KEY",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    backend = build_backend(backend_name="gpt", config=config, model_name="gpt-cli-model")

    assert backend.model_name == "gpt-cli-model"


def test_generate_returns_string_payload(monkeypatch, tmp_path: Path) -> None:
    backend = GPTBackend(model_name="gpt-test")
    monkeypatch.setattr(
        backend,
        "_build_client",
        lambda: _FakeClient(['{"status": "ok"}']),
    )

    result = backend.generate("Return JSON.", output_dir=tmp_path)

    assert result.raw_text == '{"status": "ok"}'
    assert result.structured_payload == {"status": "ok"}
    saved = json.loads((tmp_path / "response.json").read_text(encoding="utf-8"))
    assert saved == {"status": "ok"}


def test_extract_and_link_validate_json(monkeypatch, tmp_path: Path) -> None:
    backend = GPTBackend(model_name="gpt-test")
    fake_client = _FakeClient(
        [
            (
                '{"units": [{"unit_id": "u1", "unit_type": "claim", '
                '"canonical_text": "method enables observation", '
                '"label": "Method enables observation", '
                '"description": "The source states that a method enables an observation.", '
                '"source_span": "Paragraph 1"}]}'
            ),
            (
                '{"links": [{"source_unit_id": "u1", "target_unit_id": "u1", '
                '"relation_type": "related_to", "evidence": "Self-link for test."}]}'
            ),
        ]
    )
    monkeypatch.setattr(
        backend,
        "_build_client",
        lambda: fake_client,
    )

    units = backend.extract_semantic_units(
        "A method enables an observation.",
        prompt="Extract JSON.",
        output_dir=tmp_path / "extract",
    )
    links = backend.infer_typed_links(
        "A method enables an observation.",
        units.units,
        prompt="Infer JSON.",
        output_dir=tmp_path / "links",
    )

    assert isinstance(units, ExtractionResultRecord)
    assert isinstance(links, LinkInferenceResultRecord)
    assert units.units[0].canonical_text == "method enables observation"
    assert links.links[0].relation_type == "related_to"
