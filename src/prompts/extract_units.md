# Extract Semantic Units

Extract atomic semantic units from the provided document.

## Requirements
- preserve source fidelity
- avoid duplicates
- keep units concise and self-contained
- return JSON only
- emit a top-level `units` array compatible with the extraction schema
- every unit must include `unit_id`, `label`, `description`, and `source_span`
