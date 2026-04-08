# Extract Semantic Units

Extract atomic semantic units from the provided document.

## Requirements
- preserve source fidelity
- avoid duplicates
- keep units concise and self-contained
- return JSON only
- emit a top-level `units` array compatible with the extraction schema
- every unit must include `unit_id`, `unit_type`, `canonical_text`, `label`, `description`, and `source_span`
- `unit_type` must be one of: `concept`, `entity`, `observation`, `method`, `claim`
- `canonical_text` should be the normalized text form of the unit
- unit IDs must be unique within the document
