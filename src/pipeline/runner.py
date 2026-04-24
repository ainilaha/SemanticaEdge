"""Pipeline orchestration for extraction, link inference, and graph persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from src.backends.profiling import BackendCallProfileAggregate, BackendCallProfiler
from src.backends.base import LLMBackend
from src.document_graph import build_document_graph_stage, export_document_artifacts
from src.extraction import run_extraction_stage
from src.global_merge import export_global_merge_debug, merge_into_global_graph
from src.ingest import read_text_document
from src.linking import run_linking_stage
from src.schemas import SemanticUnitRecord
from src.utils.files import ensure_directory
from src.utils.prompts import load_prompt, resolve_prompt_path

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
    merge_mode: str
    canonicalization_mode: str
    prompt_mode: str
    global_new_nodes_added: int | None
    global_reused_nodes: int | None
    global_new_edges_added: int | None
    global_total_nodes: int | None
    global_total_edges: int | None
    canonical_new_nodes_added: int | None
    canonical_reused_nodes: int | None
    canonical_new_edges_added: int | None
    provenance_new_records: int | None
    canonical_total_nodes: int | None
    canonical_total_edges: int | None
    append_only_new_nodes_added: int | None
    append_only_reused_nodes: int | None
    append_only_new_edges_added: int | None
    append_only_total_nodes: int | None
    append_only_total_edges: int | None
    prompt_profile_path: Path
    prompt_profile_summary_path: Path
    prompt_profile_summary: BackendCallProfileAggregate
    prompt_profile_records: list[dict[str, object]]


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
        output_namespace: str | Path | None = None,
        merge_mode: str = "canonical",
        canonicalization_mode: str = "full",
        prompt_mode: str = "full",
        config_snapshot: dict[str, object] | None = None,
    ) -> PipelineRunResult:
        """Run extraction, linking, document-graph build, and global merge for one document."""
        source_text = read_text_document(input_path)
        document_id = input_path.stem
        storage_name = Path(output_namespace) if output_namespace is not None else Path(self.backend.name)
        backend_dir = ensure_directory(output_root / storage_name / document_id)
        profiler = BackendCallProfiler(document_id=document_id, output_dir=backend_dir)
        self.backend.set_profiler(profiler)

        units_prompt = load_prompt(resolve_prompt_path(self.prompt_root, "extract_units", prompt_mode))
        links_prompt = load_prompt(resolve_prompt_path(self.prompt_root, "infer_links", prompt_mode))
        try:
            extraction_stage = run_extraction_stage(
                self.backend,
                source_text=source_text,
                prompt=units_prompt,
                output_dir=backend_dir,
            )
            linking_stage = run_linking_stage(
                self.backend,
                source_text=source_text,
                units=extraction_stage.extraction.units,
                prompt=links_prompt,
                output_dir=backend_dir,
                unit_id_mapping=extraction_stage.unit_id_mapping,
            )
            document_stage = build_document_graph_stage(
                document_id=document_id,
                title=input_path.stem,
                extraction=extraction_stage.extraction,
                links=linking_stage.links,
            )
            heuristic_warning = _generic_category_warning(document_stage.document.units)
            export_document_artifacts(
                backend_dir,
                extraction=extraction_stage.extraction,
                links=linking_stage.links,
                document=document_stage.document,
                graph=document_stage.graph,
                config_snapshot=config_snapshot,
            )

            global_merge = None
            if self.backend.name in {"qwen", "gpt"}:
                global_merge = merge_into_global_graph(
                    output_root,
                    storage_name,
                    document_stage.graph,
                    merge_mode=merge_mode,
                    canonicalization_mode=canonicalization_mode,
                )
                export_global_merge_debug(backend_dir, global_merge)

            profile_summary = profiler.flush()
            return PipelineRunResult(
                document_id=document_id,
                output_dir=backend_dir,
                unit_count=document_stage.validation_report.unit_count,
                link_count=document_stage.validation_report.link_count,
                node_count=document_stage.validation_report.node_count,
                edge_count=document_stage.validation_report.edge_count,
                relation_distribution=document_stage.validation_report.relation_distribution,
                unit_type_distribution=document_stage.validation_report.unit_type_distribution,
                graph_validation_passed=document_stage.validation_report.graph_validation_passed,
                heuristic_warning=heuristic_warning,
                merge_mode=merge_mode,
                canonicalization_mode=canonicalization_mode,
                prompt_mode=prompt_mode,
                global_new_nodes_added=None if global_merge is None else global_merge.new_nodes_added,
                global_reused_nodes=None if global_merge is None else global_merge.reused_nodes,
                global_new_edges_added=None if global_merge is None else global_merge.new_edges_added,
                global_total_nodes=None if global_merge is None else global_merge.total_nodes,
                global_total_edges=None if global_merge is None else global_merge.total_edges,
                canonical_new_nodes_added=None if global_merge is None else global_merge.new_canonical_nodes,
                canonical_reused_nodes=None if global_merge is None else global_merge.reused_canonical_nodes,
                canonical_new_edges_added=None if global_merge is None else global_merge.new_canonical_edges,
                provenance_new_records=None if global_merge is None else global_merge.new_provenance_records,
                canonical_total_nodes=None if global_merge is None else global_merge.canonical_total_nodes,
                canonical_total_edges=None if global_merge is None else global_merge.canonical_total_edges,
                append_only_new_nodes_added=(
                    None
                    if global_merge is None or merge_mode != "append_only"
                    else global_merge.new_nodes_added
                ),
                append_only_reused_nodes=(
                    None
                    if global_merge is None or merge_mode != "append_only"
                    else global_merge.reused_nodes
                ),
                append_only_new_edges_added=(
                    None
                    if global_merge is None or merge_mode != "append_only"
                    else global_merge.new_edges_added
                ),
                append_only_total_nodes=(
                    None
                    if global_merge is None or merge_mode != "append_only"
                    else global_merge.total_nodes
                ),
                append_only_total_edges=(
                    None
                    if global_merge is None or merge_mode != "append_only"
                    else global_merge.total_edges
                ),
                prompt_profile_path=profiler.profile_path,
                prompt_profile_summary_path=profiler.summary_path,
                prompt_profile_summary=profile_summary,
                prompt_profile_records=[asdict(record) for record in profiler.records],
            )
        finally:
            if not profiler.profile_path.exists() or not profiler.summary_path.exists():
                profiler.flush()
            self.backend.set_profiler(None)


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
