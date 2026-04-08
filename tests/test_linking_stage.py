"""Tests for conservative link filtering in the linking stage."""

from pathlib import Path

from src.backends.base import BackendResult, LLMBackend
from src.linking.stage import run_linking_stage
from src.schemas import LinkInferenceResultRecord, LinkRecord, SemanticUnitRecord


class StubLinkBackend(LLMBackend):
    """Test backend that returns a fixed link set."""

    def __init__(self, *, backend_name: str, links: LinkInferenceResultRecord) -> None:
        super().__init__(model_name="stub-model")
        self._backend_name = backend_name
        self._links = links

    @property
    def name(self) -> str:
        return self._backend_name

    def generate(self, prompt: str, *, output_dir: Path) -> BackendResult:
        raise NotImplementedError

    def extract_semantic_units(self, source_text: str, *, prompt: str, output_dir: Path):
        raise NotImplementedError

    def infer_typed_links(
        self,
        source_text: str,
        units: list[SemanticUnitRecord],
        *,
        prompt: str,
        output_dir: Path,
    ) -> LinkInferenceResultRecord:
        return self._links


def make_unit(unit_id: str, canonical_text: str) -> SemanticUnitRecord:
    return SemanticUnitRecord(
        unit_id=unit_id,
        unit_type="claim",
        canonical_text=canonical_text,
        label=canonical_text,
        description=canonical_text,
        source_span="Paragraph 1",
    )


def test_run_linking_stage_drops_weak_related_to_for_qwen(tmp_path: Path) -> None:
    backend = StubLinkBackend(
        backend_name="qwen",
        links=LinkInferenceResultRecord(
            links=[
                LinkRecord(
                    source_unit_id="u1",
                    target_unit_id="u2",
                    relation_type="related_to",
                    evidence="Both statements appear in the paragraph.",
                )
            ]
        ),
    )
    units = [
        make_unit("u1", "low temperature extraction improves determinism"),
        make_unit("u2", "strict json outputs reduce downstream parsing errors"),
    ]

    result = run_linking_stage(
        backend,
        source_text="text",
        units=units,
        prompt="prompt",
        output_dir=tmp_path,
        unit_id_mapping={"u1": "u1", "u2": "u2"},
    )

    assert result.links.links == []


def test_run_linking_stage_keeps_explicit_related_to_for_qwen(tmp_path: Path) -> None:
    backend = StubLinkBackend(
        backend_name="qwen",
        links=LinkInferenceResultRecord(
            links=[
                LinkRecord(
                    source_unit_id="u1",
                    target_unit_id="u2",
                    relation_type="related_to",
                    evidence="The text explicitly states these claims are related.",
                )
            ]
        ),
    )
    units = [
        make_unit("u1", "semantic units are linked"),
        make_unit("u2", "graph construction depends on linked semantic units"),
    ]

    result = run_linking_stage(
        backend,
        source_text="text",
        units=units,
        prompt="prompt",
        output_dir=tmp_path,
        unit_id_mapping={"u1": "u1", "u2": "u2"},
    )

    assert len(result.links.links) == 1


def test_run_linking_stage_leaves_gpt_behavior_unchanged(tmp_path: Path) -> None:
    backend = StubLinkBackend(
        backend_name="gpt",
        links=LinkInferenceResultRecord(
            links=[
                LinkRecord(
                    source_unit_id="u1",
                    target_unit_id="u2",
                    relation_type="related_to",
                    evidence="Both statements appear in the paragraph.",
                )
            ]
        ),
    )
    units = [
        make_unit("u1", "low temperature extraction improves determinism"),
        make_unit("u2", "strict json outputs reduce downstream parsing errors"),
    ]

    result = run_linking_stage(
        backend,
        source_text="text",
        units=units,
        prompt="prompt",
        output_dir=tmp_path,
        unit_id_mapping={"u1": "u1", "u2": "u2"},
    )

    assert len(result.links.links) == 1
