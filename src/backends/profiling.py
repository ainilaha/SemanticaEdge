"""Helpers for recording per-call backend profiling during one document run."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from src.utils.files import ensure_directory, write_json


def estimate_token_count(text: str) -> int:
    """Estimate token count conservatively using a simple character heuristic."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


@dataclass(slots=True)
class BackendCallProfileRecord:
    """One profiled backend call."""

    document_id: str
    stage: str
    backend: str
    prompt_chars: int
    prompt_tokens_est: int
    response_chars: int
    response_tokens_est: int
    latency_sec: float
    success: bool
    repair_count: int
    error: str


@dataclass(slots=True)
class BackendCallProfileAggregate:
    """Aggregate prompt/response metrics for one document run."""

    total_api_calls: int = 0
    total_prompt_chars: int = 0
    total_prompt_tokens_est: int = 0
    total_response_chars: int = 0
    total_response_tokens_est: int = 0
    total_latency_sec: float = 0.0
    mean_latency_sec_per_call: float = 0.0
    mean_prompt_tokens_est_per_call: float = 0.0
    mean_response_tokens_est_per_call: float = 0.0
    total_repair_calls: int = 0

    def to_dict(self) -> dict[str, float | int]:
        """Return a JSON-serializable representation."""
        return asdict(self)


class BackendCallProfiler:
    """Collect, aggregate, and persist backend call profiling records."""

    def __init__(self, *, document_id: str, output_dir: Path) -> None:
        self.document_id = document_id
        self.output_dir = output_dir
        self.records: list[BackendCallProfileRecord] = []
        self.profile_path = output_dir / "prompt_profile.csv"
        self.summary_path = output_dir / "prompt_profile_summary.json"

    def record(
        self,
        *,
        stage: str,
        backend: str,
        prompt_text: str,
        response_text: str,
        latency_sec: float,
        success: bool,
        repair_count: int = 0,
        error: str = "",
    ) -> None:
        """Append one profile record for a backend call."""
        self.records.append(
            BackendCallProfileRecord(
                document_id=self.document_id,
                stage=stage,
                backend=backend,
                prompt_chars=len(prompt_text),
                prompt_tokens_est=estimate_token_count(prompt_text),
                response_chars=len(response_text),
                response_tokens_est=estimate_token_count(response_text),
                latency_sec=round(latency_sec, 6),
                success=success,
                repair_count=repair_count,
                error=error,
            )
        )

    def aggregate(self) -> BackendCallProfileAggregate:
        """Compute aggregate metrics for the currently collected records."""
        total_api_calls = len(self.records)
        total_prompt_chars = sum(record.prompt_chars for record in self.records)
        total_prompt_tokens_est = sum(record.prompt_tokens_est for record in self.records)
        total_response_chars = sum(record.response_chars for record in self.records)
        total_response_tokens_est = sum(record.response_tokens_est for record in self.records)
        total_latency_sec = round(sum(record.latency_sec for record in self.records), 6)
        total_repair_calls = sum(1 for record in self.records if record.stage == "repair")

        if total_api_calls == 0:
            return BackendCallProfileAggregate()

        return BackendCallProfileAggregate(
            total_api_calls=total_api_calls,
            total_prompt_chars=total_prompt_chars,
            total_prompt_tokens_est=total_prompt_tokens_est,
            total_response_chars=total_response_chars,
            total_response_tokens_est=total_response_tokens_est,
            total_latency_sec=total_latency_sec,
            mean_latency_sec_per_call=round(total_latency_sec / total_api_calls, 6),
            mean_prompt_tokens_est_per_call=round(total_prompt_tokens_est / total_api_calls, 6),
            mean_response_tokens_est_per_call=round(total_response_tokens_est / total_api_calls, 6),
            total_repair_calls=total_repair_calls,
        )

    def flush(self) -> BackendCallProfileAggregate:
        """Persist per-call CSV and aggregate JSON artifacts to the output directory."""
        ensure_directory(self.output_dir)
        fieldnames = list(BackendCallProfileRecord.__dataclass_fields__.keys())
        with self.profile_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for record in self.records:
                writer.writerow(asdict(record))

        aggregate = self.aggregate()
        write_json(
            self.summary_path,
            {
                "document_id": self.document_id,
                "token_estimation_method": "approx_chars_div_4",
                "aggregate": aggregate.to_dict(),
            },
        )
        return aggregate
