"""Tests for deterministic structured canonical normalization."""

from src.canonicalization import canonical_node_key, canonical_substrate_key, normalize_canonical_text


def test_canonical_substrate_key_merges_optional_modifier_variants() -> None:
    assert (
        canonical_substrate_key("graph supports better downstream interpretation")
        == canonical_substrate_key("graph supports interpretation")
    )


def test_canonical_substrate_key_normalizes_extracted_units_phrase() -> None:
    assert (
        canonical_substrate_key("contradiction between extracted units should be explicit")
        == canonical_substrate_key("contradiction between units should be explicit")
    )


def test_canonical_substrate_key_normalizes_when_template() -> None:
    assert (
        canonical_substrate_key("when normalization happens, graph supports interpretation")
        == "normalization happens enables graph supports interpretation"
    )


def test_canonical_substrate_key_normalizes_helps_and_improves_templates() -> None:
    assert canonical_substrate_key("canonical text field helps normalize mentions") == (
        "canonical text field enables normalize mentions"
    )
    assert canonical_substrate_key("normalization improves stable graph nodes") == (
        "normalization causes improved stable graph nodes"
    )


def test_weak_canonicalization_keeps_only_minimal_cleanup() -> None:
    assert normalize_canonical_text(" Alpha...  ", mode="weak") == "alpha..."
    assert canonical_node_key(" Alpha...  ", mode="weak") == "alpha..."


def test_weak_canonical_substrate_key_does_not_apply_stronger_rewrites() -> None:
    assert (
        canonical_substrate_key(
            "graph supports better downstream interpretation",
            mode="weak",
        )
        != canonical_substrate_key("graph supports interpretation", mode="weak")
    )
