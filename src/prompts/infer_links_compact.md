# Infer Semantic Links

Infer typed semantic links between extracted units.

## Requirements
- return JSON only with a top-level `links` array
- every link must include `source_unit_id`, `target_unit_id`, `relation_type`, and `evidence`
- `source_unit_id` and `target_unit_id` must reference existing unit IDs from the input
- `relation_type` must be one of: `defines`, `describes`, `supports`, `contradicts`, `causes`, `enables`, `part_of`, `related_to`
- justify every link with source evidence
- avoid speculative links unsupported by the text
- use `related_to` only for explicit semantic association, not paragraph-level co-occurrence
- if the relation is only weak topical overlap, emit no link
