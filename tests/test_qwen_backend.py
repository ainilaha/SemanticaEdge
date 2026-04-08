"""Tests for Qwen backend utilities that do not require network access."""

from pathlib import Path

from src.backends.qwen_backend import QwenBackend
from src.schemas import ExtractionResultRecord, LinkInferenceResultRecord


class RepairingQwenBackend(QwenBackend):
    """Local test double that avoids network calls during repair."""

    def _repair_json_content(self, malformed_content: str, output_path: Path) -> str:
        output_path.write_text(malformed_content, encoding="utf-8")
        return (
            '{"units": [{"unit_id": "u1", "unit_type": "claim", '
            '"canonical_text": "Canonical claim", "label": "Claim", '
            '"description": "A test unit", "source_span": "span"}]}'
        )

    def _repair_invalid_fields(self, *, payload: object, schema_type: type[object], validation_error: Exception, output_path: Path) -> str:
        output_path.write_text(str(payload), encoding="utf-8")
        if schema_type is ExtractionResultRecord:
            return (
                '{"units": [{"unit_id": "u1", "unit_type": "claim", '
                '"canonical_text": "Canonical claim", "label": "Claim", '
                '"description": "A test unit", "source_span": "span"}]}'
            )
        return (
            '{"links": [{"source_unit_id": "u1", "target_unit_id": "u2", '
            '"relation_type": "causes", "evidence": "Observed in source."}]}'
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
        normalized_output_path=None,
    )
    assert result.units[0].unit_id == "u1"
    assert result.units[0].unit_type == "claim"


def test_validate_model_output_normalizes_near_schema_labels(tmp_path: Path) -> None:
    backend = QwenBackend(model_name="qwen-test")
    result = backend._validate_model_output(
        (
            '{"links": [{"source_unit_id": "u1", "target_unit_id": "u2", '
            '"relation_type": "facilitates", "evidence": "Observed in source."}]}'
        ),
        LinkInferenceResultRecord,
        repair_output_path=None,
        normalized_output_path=tmp_path / "normalized.json",
    )
    assert result.links[0].relation_type == "enables"


def test_validate_model_output_normalizes_canonical_text(tmp_path: Path) -> None:
    backend = QwenBackend(model_name="qwen-test")
    result = backend._validate_model_output(
        (
            '{"units": [{"unit_id": "u1", "unit_type": "claim", '
            '"canonical_text": "when a method enabling an observation", "label": "Claim", '
            '"description": "A test unit", "source_span": "span"}]}'
        ),
        ExtractionResultRecord,
        repair_output_path=None,
        normalized_output_path=tmp_path / "normalized.json",
    )
    assert result.units[0].canonical_text == "method enables observation"


def test_validate_model_output_repairs_invalid_fields_once(tmp_path: Path) -> None:
    backend = RepairingQwenBackend(model_name="qwen-test")
    result = backend._validate_model_output(
        (
            '{"units": [{"unit_id": "u1", "unit_type": "unknown_type", '
            '"canonical_text": "Canonical claim", "label": "Claim", '
            '"description": "A test unit", "source_span": "span"}]}'
        ),
        ExtractionResultRecord,
        repair_output_path=tmp_path / "repair.json",
        normalized_output_path=tmp_path / "normalized.json",
    )
    assert result.units[0].unit_type == "claim"


def test_validate_model_output_repairs_malformed_json(tmp_path: Path) -> None:
    backend = RepairingQwenBackend(model_name="qwen-test")
    result = backend._validate_model_output(
        '{"units": [',
        ExtractionResultRecord,
        repair_output_path=tmp_path / "repair.json",
        normalized_output_path=tmp_path / "normalized.json",
    )
    assert result.units[0].label == "Claim"
