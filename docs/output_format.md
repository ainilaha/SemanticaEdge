# Output Format

This project writes one run per document under `outputs/<backend>/<document_id>/`.

## Artifacts

### `document.json`
Combined validated artifact for a single source document.
- includes `document_id`
- includes `title`
- includes validated `units`
- includes validated `links`

### `extract_units_raw.json`
Raw backend response returned by the extraction call before schema validation.
- useful for debugging prompt behavior
- may include provider metadata beyond the final normalized artifact

### `units.json`
Validated extraction output.
- top-level `units` array
- each unit includes `unit_id`, `label`, `description`, and `source_span`

### `infer_links_raw.json`
Raw backend response returned by the link-inference call before schema validation.
- useful for debugging relation generation
- may include provider metadata beyond the final normalized artifact

### `links.json`
Validated link output.
- top-level `links` array
- each link includes `source_unit_id`, `target_unit_id`, `relation_type`, and `evidence`
- every source and target ID must reference an existing unit ID in the same document

### `graph.json`
Serialized graph artifact produced after validation.
- contains graph nodes derived from units
- contains graph edges derived from links
- written in NetworkX node-link JSON form

### `config_snapshot.json`
Saved run configuration for reproducibility.
- records backend selection
- records model name
- records temperature and retry settings
- records input path and config path
