"""Tests for Qwen backend utilities that do not require network access."""

from pathlib import Path

from src.backends.qwen_backend import QwenBackend
from src.schemas import ExtractionResultRecord


class RepairingQwenBackend(QwenBackend):
    """Local test double that avoids network calls during repair."""

    def _repair_json_content(self, malformed_content: str, output_path: Path) -> str:
        output_path.write_text(malformed_content, encoding="utf-8")
        return (
            '{"units": [{"unit_id": "u1", "unit_type": "claim", '
            '"canonical_text": "Canonical claim", "label": "Claim", '
            '"description": "A test unit", "source_span": "span"}]}'
        )


def test_validate_model_output_accepts_valid_json() -> None:
    backend = QwenBackend(model_name="qwen-test")
    result = backend._validate_model_output(
        (
            '{"units": [{"unit_id": "u1", "unit_type": "claim", '
            '"canonical_text": "Canonical claim", "label": "Claim", '
            '"description": "A test unit", "source_span": "span"}]}'
        ),
        ExtractionResultRecord,
        repair_output_path=None,
    )
    assert result.units[0].unit_id == "u1"
    assert result.units[0].unit_type == "claim"


def test_validate_model_output_repairs_once(tmp_path: Path) -> None:
    backend = RepairingQwenBackend(model_name="qwen-test")
    result = backend._validate_model_output(
        '{"units": [',
        ExtractionResultRecord,
        repair_output_path=tmp_path / "repair.json",
    )
    assert result.units[0].label == "Claim"
