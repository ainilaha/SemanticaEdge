"""Tests for backend call profiling artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.backends import GPTBackend
from src.pipeline import PipelineRunner


def test_runner_writes_prompt_profile_artifacts(tmp_path: Path) -> None:
    input_path = tmp_path / "document.txt"
    input_path.write_text("A method supports an observation.", encoding="utf-8")

    runner = PipelineRunner(
        backend=GPTBackend(model_name="gpt-test"),
        prompt_root=Path("src/prompts"),
    )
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
