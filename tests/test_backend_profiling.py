"""Tests for backend call profiling artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.backends import GPTBackend
from src.pipeline import PipelineRunner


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


def test_runner_writes_prompt_profile_artifacts(tmp_path: Path) -> None:
    input_path = tmp_path / "document.txt"
    input_path.write_text("A method supports an observation.", encoding="utf-8")

    runner = PipelineRunner(
        backend=GPTBackend(model_name="gpt-test"),
        prompt_root=Path("src/prompts"),
    )
    fake_client = _FakeClient(
        [
            (
                '{"units": [{"unit_id": "u1", "unit_type": "claim", '
                '"canonical_text": "method supports observation", '
                '"label": "Method supports observation", '
                '"description": "A method supports an observation.", '
                '"source_span": "Paragraph 1"}]}'
            ),
            (
                '{"links": [{"source_unit_id": "u1", "target_unit_id": "u1", '
                '"relation_type": "related_to", '
                '"evidence": "The source uses one proposition only."}]}'
            ),
        ]
    )
    runner.backend._build_client = lambda: fake_client  # type: ignore[method-assign]
    result = runner.run_path(input_path, tmp_path / "outputs")

    assert result.prompt_profile_path.exists()
    assert result.prompt_profile_summary_path.exists()
    assert result.prompt_profile_summary.total_api_calls == 2
    assert result.prompt_profile_summary.total_prompt_tokens_est > 0

    with result.prompt_profile_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert [row["stage"] for row in rows] == ["extraction", "linking"]
    assert all(int(row["prompt_tokens_est"]) > 0 for row in rows)

    summary_payload = json.loads(result.prompt_profile_summary_path.read_text(encoding="utf-8"))
    assert summary_payload["token_estimation_method"] == "approx_chars_div_4"
    assert summary_payload["aggregate"]["total_api_calls"] == 2
