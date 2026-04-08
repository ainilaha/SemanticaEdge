"""Configuration loading helpers for experiment runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

import yaml

BEIJING_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_TIMEOUT_SECONDS = 180


@dataclass(slots=True)
class ProjectConfig:
    """Flat runtime configuration used by experiment scripts."""

    backend: str
    model_name: str
    temperature: float
    max_retries: int
    output_root: Path
    data_root: Path
    timeout_seconds: int
    prompt_root: Path = Path("src/prompts")
    api_key_env: str = "DASHSCOPE_API_KEY"
    base_url: str = BEIJING_BASE_URL


def load_project_config(path: Path) -> ProjectConfig:
    """Load flat project configuration from a YAML file."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ProjectConfig(
        backend=str(payload.get("backend", "qwen")),
        model_name=str(payload.get("model_name", "qwen-max")),
        temperature=float(payload.get("temperature", 0.0)),
        max_retries=int(payload.get("max_retries", 2)),
        output_root=Path(str(payload.get("output_root", "outputs"))),
        data_root=Path(str(payload.get("data_root", "data/raw/samples"))),
        timeout_seconds=int(os.getenv("DASHSCOPE_TIMEOUT_SECONDS", payload.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS))),
        base_url=str(os.getenv("DASHSCOPE_BASE_URL", payload.get("base_url", BEIJING_BASE_URL))),
    )
