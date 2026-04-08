# Infer Semantic Links

Infer typed links between extracted semantic units.

## Requirements
- assign explicit relation types
- justify links with source evidence
- avoid speculative links unsupported by the text
- use `related_to` only for explicit semantic association, not for mere co-occurrence in the same paragraph
- if a pair of units only overlaps topically and is not supported by a clear dependency, definition, support, enablement, contradiction, cause, or part-whole relation, do not emit a link
- return JSON only
- emit a top-level `links` array compatible with the link schema
- every link must include `source_unit_id`, `target_unit_id`, `relation_type`, and `evidence`
- `source_unit_id` and `target_unit_id` must reference existing unit IDs from the input
- `relation_type` must be one of: `defines`, `describes`, `supports`, `contradicts`, `causes`, `enables`, `part_of`, `related_to`
