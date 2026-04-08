"""Pipeline orchestration for extraction, link inference, and graph persistence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from networkx.readwrite import json_graph

from src.backends.base import LLMBackend
from src.graph import build_semantic_graph, merge_into_global_graph, validate_document_graph
from src.ingest import read_text_document
from src.schemas import DocumentRecord, SemanticUnitRecord
from src.utils.files import ensure_directory, write_json
from src.utils.prompts import load_prompt

GENERIC_CATEGORY_WORDS = {
    "concept",
    "entity",
    "observation",
    "method",
    "claim",
    "requirement",
    "process",
    "result",
    "hypothesis",
}


@dataclass(slots=True)
class PipelineRunResult:
    """Summary of one completed pipeline run."""

    document_id: str
    output_dir: Path
    unit_count: int
    link_count: int
    node_count: int
    edge_count: int
    relation_distribution: dict[str, int]
    unit_type_distribution: dict[str, int]
    graph_validation_passed: bool
    heuristic_warning: str | None
    global_new_nodes_added: int | None
    global_reused_nodes: int | None
    global_new_edges_added: int | None
    global_total_nodes: int | None
    global_total_edges: int | None


@dataclass(slots=True)
class PipelineRunner:
    """Coordinate prompt loading, backend execution, and artifact persistence."""

    backend: LLMBackend
    prompt_root: Path

    def run_path(
        self,
        input_path: Path,
        output_root: Path,
        *,
        config_snapshot: dict[str, object] | None = None,
    ) -> PipelineRunResult:
        """Run extraction, link inference, and graph construction for one text document."""
        source_text = read_text_document(input_path)
        document_id = input_path.stem
        backend_dir = ensure_directory(output_root / self.backend.name / document_id)

        units_prompt = load_prompt(self.prompt_root / "extract_units.md")
        links_prompt = load_prompt(self.prompt_root / "infer_links.md")

        units_result = self.backend.extract_semantic_units(
            source_text,
            prompt=units_prompt,
            output_dir=backend_dir,
        )
        links_result = self.backend.infer_typed_links(
            source_text,
            units_result.units,
            prompt=links_prompt,
            output_dir=backend_dir,
        )

        document = DocumentRecord(
            document_id=document_id,
            title=input_path.stem,
            units=units_result.units,
            links=links_result.links,
        )
        validation_report = validate_document_graph(document)
        graph = build_semantic_graph(document)
        heuristic_warning = _generic_category_warning(document.units)

        write_json(backend_dir / "units.json", units_result.model_dump())
        write_json(backend_dir / "links.json", links_result.model_dump())
        write_json(backend_dir / "document.json", document.model_dump())
        write_json(backend_dir / "graph.json", json_graph.node_link_data(graph))
        if config_snapshot is not None:
            write_json(backend_dir / "config_snapshot.json", config_snapshot)

        global_merge = None
        if self.backend.name == "qwen":
            global_merge = merge_into_global_graph(output_root, self.backend.name, graph)

        return PipelineRunResult(
            document_id=document_id,
            output_dir=backend_dir,
            unit_count=validation_report.unit_count,
            link_count=validation_report.link_count,
            node_count=validation_report.node_count,
            edge_count=validation_report.edge_count,
            relation_distribution=validation_report.relation_distribution,
            unit_type_distribution=validation_report.unit_type_distribution,
            graph_validation_passed=validation_report.graph_validation_passed,
            heuristic_warning=heuristic_warning,
            global_new_nodes_added=None if global_merge is None else global_merge.new_nodes_added,
            global_reused_nodes=None if global_merge is None else global_merge.reused_nodes,
            global_new_edges_added=None if global_merge is None else global_merge.new_edges_added,
            global_total_nodes=None if global_merge is None else global_merge.total_nodes,
            global_total_edges=None if global_merge is None else global_merge.total_edges,
        )


def _generic_category_warning(units: list[SemanticUnitRecord]) -> str | None:
    """Warn when extraction overproduces single-token generic category labels."""
    if not units:
        return None

    generic_count = sum(1 for unit in units if _is_generic_category_unit(unit))
    ratio = generic_count / len(units)
    if ratio > 0.4:
        percent = round(ratio * 100)
        return (
            f"{percent}% of units are single generic category words; "
            "consider more proposition-centered extraction."
        )
    return None


def _is_generic_category_unit(unit: SemanticUnitRecord) -> bool:
    """Identify units that look like generic category fragments rather than propositions."""
    candidates = [unit.label, unit.canonical_text]
    for value in candidates:
        token = value.strip().lower()
        if " " not in token and token in GENERIC_CATEGORY_WORDS:
            return True
    return False
