# Output Format

This project writes one run per document under `outputs/<model_name>/<condition>/<document_id>/`.

## Relation Ontology

Allowed link relation types:
- `defines`
- `describes`
- `supports`
- `contradicts`
- `causes`
- `enables`
- `part_of`
- `related_to`

## Artifacts

### `document.json`
Combined validated artifact for a single source document.
- includes `document_id`
- includes `title`
- includes validated `units`
- includes validated `links`
- unit IDs must be unique within the document

### `extract_units_raw.json`
Raw backend response returned by the extraction call before schema validation.
- useful for debugging prompt behavior
- may include provider metadata beyond the final normalized artifact

### `units.json`
Validated extraction output.
- top-level `units` array
- each unit includes `unit_id`, `unit_type`, `canonical_text`, `label`, `description`, and `source_span`
- `unit_type` must be one of: `concept`, `entity`, `observation`, `method`, `claim`

### `infer_links_raw.json`
Raw backend response returned by the link-inference call before schema validation.
- useful for debugging relation generation
- may include provider metadata beyond the final normalized artifact

### `links.json`
Validated link output.
- top-level `links` array
- each link includes `source_unit_id`, `target_unit_id`, `relation_type`, and `evidence`
- every source and target ID must reference an existing unit ID in the same document
- `relation_type` must be from the controlled ontology above

### `graph.json`
Serialized graph artifact produced after validation.
- contains graph nodes derived from units
- contains graph edges derived from links
- node attributes include `unit_type`, `canonical_text`, `label`, and `description`
- edge attributes include `relation_type` and `evidence`
- written in NetworkX node-link JSON form

### `config_snapshot.json`
Saved run configuration for reproducibility.
- records backend selection
- records model name
- records temperature and retry settings
- records input path and config path

### `summary.json`
Combined multi-document stability summary written under `outputs/<model_name>/<condition>/summary.json`.
- includes one summary entry per processed document
- includes unit, link, node, and edge counts
- includes relation and unit-type distributions
- includes graph validation status per document
