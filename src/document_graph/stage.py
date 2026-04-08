"""Document-graph stage for validated document assembly and graph export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from networkx.readwrite import json_graph

from src.graph import build_semantic_graph, validate_document_graph
from src.schemas import DocumentRecord, LinkInferenceResultRecord, LinkRecord, ExtractionResultRecord
from src.utils.files import write_json


@dataclass(slots=True)
class DocumentGraphStageResult:
    """Validated per-document graph state and summary metrics."""

    document: DocumentRecord
    graph: object
    validation_report: object


def remap_link_unit_ids(links_result: LinkInferenceResultRecord, unit_id_mapping: dict[str, str]) -> LinkInferenceResultRecord:
    """Remap link endpoints onto kept unit IDs after within-document deduplication."""
    if not unit_id_mapping:
        return links_result

    remapped_links = [
        LinkRecord(
            source_unit_id=unit_id_mapping.get(link.source_unit_id, link.source_unit_id),
            target_unit_id=unit_id_mapping.get(link.target_unit_id, link.target_unit_id),
            relation_type=link.relation_type,
            evidence=link.evidence,
        )
        for link in links_result.links
    ]
    return LinkInferenceResultRecord(links=remapped_links)


def build_document_graph_stage(
    *,
    document_id: str,
    title: str,
    extraction: ExtractionResultRecord,
    links: LinkInferenceResultRecord,
) -> DocumentGraphStageResult:
    """Build and validate the per-document graph from extraction and linking outputs."""
    document = DocumentRecord(
        document_id=document_id,
        title=title,
        units=extraction.units,
        links=links.links,
    )
    validation_report = validate_document_graph(document)
    graph = build_semantic_graph(document)
    return DocumentGraphStageResult(
        document=document,
        graph=graph,
        validation_report=validation_report,
    )


def export_document_artifacts(
    output_dir: Path,
    *,
    extraction: ExtractionResultRecord,
    links: LinkInferenceResultRecord,
    document: DocumentRecord,
    graph: object,
    config_snapshot: dict[str, object] | None,
) -> None:
    """Write the stable per-document artifact set without changing filenames."""
    write_json(output_dir / "units.json", extraction.model_dump())
    write_json(output_dir / "links.json", links.model_dump())
    write_json(output_dir / "document.json", document.model_dump())
    write_json(output_dir / "graph.json", json_graph.node_link_data(graph))
    if config_snapshot is not None:
        write_json(output_dir / "config_snapshot.json", config_snapshot)
