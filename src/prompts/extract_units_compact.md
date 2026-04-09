# Extract Semantic Units

Extract proposition-centered semantic units from the document.

## Requirements
- preserve source fidelity and avoid outside knowledge
- return the smallest set of units that preserves meaningful propositions and dependencies
- use one unit per proposition unless splitting is needed for a meaningful link
- keep mechanism and outcome separate when the text states an explicit causal or functional dependency
- avoid paraphrastic duplicates, shortened restatements, and fragmentary category nodes
- collapse typed lists or capability lists into one unit unless list members are independently elaborated or support distinct links
- keep `description` grounded in the source text
- return JSON only with a top-level `units` array
- every unit must include `unit_id`, `unit_type`, `canonical_text`, `label`, `description`, and `source_span`
- `unit_type` must be one of: `concept`, `entity`, `observation`, `method`, `claim`
- `canonical_text` must be short, declarative, source-grounded, and stable in form
- preserve semantically essential trailing phrases in `canonical_text`
- prefer base verb and stable subject-verb-object form when possible
- remove subordinate lead-ins such as `when`, `if`, or `the fact that` from `canonical_text`
- unit IDs must be unique within the document

Example:
- prefer `method enables observation` over `when a method enables an observation`
