"""Tests for deterministic extraction consistency stabilization."""

from src.pipeline.extraction_consistency import remap_link_unit_ids, stabilize_extraction_units
from src.schemas import ExtractionResultRecord, LinkInferenceResultRecord, LinkRecord, SemanticUnitRecord


def make_unit(
    unit_id: str,
    canonical_text: str,
    *,
    source_span: str = "Paragraph 1",
    unit_type: str = "claim",
) -> SemanticUnitRecord:
    return SemanticUnitRecord(
        unit_id=unit_id,
        unit_type=unit_type,
        canonical_text=canonical_text,
        label=canonical_text,
        description="Source-grounded proposition.",
        source_span=source_span,
    )


def test_stabilize_extraction_units_merges_exact_canonical_duplicates() -> None:
    extraction = ExtractionResultRecord(
        units=[
            make_unit("u2", "method enables observation"),
            make_unit("u1", "method enables observation"),
        ]
    )

    result = stabilize_extraction_units(extraction)

    assert len(result.extraction.units) == 1
    assert result.extraction.units[0].unit_id == "u1"
    assert result.debug_records[1]["action"] == "merged"
    assert result.debug_records[1]["reason"] == "exact_canonical_match"


def test_stabilize_extraction_units_merges_trivial_variants_with_same_span() -> None:
    extraction = ExtractionResultRecord(
        units=[
            make_unit("u2", "method can enables observation"),
            make_unit("u1", "method enables observation"),
        ]
    )

    result = stabilize_extraction_units(extraction)

    assert len(result.extraction.units) == 1
    assert result.extraction.units[0].unit_id == "u1"
    assert result.debug_records[1]["action"] == "merged"
    assert result.debug_records[1]["reason"] == "trivial_canonical_variant"
    assert result.unit_id_mapping == {"u1": "u1", "u2": "u1"}


def test_stabilize_extraction_units_flags_near_duplicates_with_different_spans() -> None:
    extraction = ExtractionResultRecord(
        units=[
            make_unit("u1", "method enables observation", source_span="Paragraph 1"),
            make_unit("u2", "method can enables observation", source_span="Paragraph 2"),
        ]
    )

    result = stabilize_extraction_units(extraction)

    assert len(result.extraction.units) == 2
    assert any(record["action"] == "flagged" for record in result.debug_records)


def test_remap_link_unit_ids_rewrites_dropped_unit_references() -> None:
    links = LinkInferenceResultRecord(
        links=[
            LinkRecord(
                source_unit_id="u2",
                target_unit_id="u3",
                relation_type="supports",
                evidence="Source text",
            )
        ]
    )

    remapped = remap_link_unit_ids(links, {"u1": "u1", "u2": "u1", "u3": "u3"})

    assert remapped.links[0].source_unit_id == "u1"
    assert remapped.links[0].target_unit_id == "u3"


def test_stabilize_extraction_units_merges_enumeration_variants() -> None:
    extraction = ExtractionResultRecord(
        units=[
            make_unit("u1", "semantic unit describes concept"),
            make_unit("u2", "semantic unit describes observation"),
            make_unit("u3", "semantic unit describes method"),
            make_unit("u4", "semantic unit describes causal claim"),
        ]
    )

    result = stabilize_extraction_units(extraction)

    assert len(result.extraction.units) == 1
    assert result.extraction.units[0].unit_id == "u1"
    assert (
        result.extraction.units[0].canonical_text
        == "semantic unit describes causal claim, concept, method, and observation"
    )
    assert result.unit_id_mapping == {"u1": "u1", "u2": "u1", "u3": "u1", "u4": "u1"}
    merged_records = [record for record in result.debug_records if record["reason"] == "enumeration_variant_merge"]
    assert len(merged_records) == 3


def test_stabilize_extraction_units_prefers_fuller_truncation_variant() -> None:
    extraction = ExtractionResultRecord(
        units=[
            make_unit("u1", "semantic knowledge systems benefit from decomposing scientific claims"),
            make_unit(
                "u2",
                "semantic knowledge systems benefit from decomposing scientific claims into small typed semantic units",
            ),
        ]
    )

    result = stabilize_extraction_units(extraction)

    assert len(result.extraction.units) == 1
    assert result.extraction.units[0].unit_id == "u2"
    assert (
        result.extraction.units[0].canonical_text
        == "semantic knowledge systems benefit from decomposing scientific claims into small typed semantic units"
    )
    assert result.unit_id_mapping == {"u1": "u2", "u2": "u2"}
