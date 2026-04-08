# Extract Semantic Units

Extract semantic units from the provided document with an emphasis on proposition-centered semantic compactness, dependency preservation, and source fidelity.

## Requirements
- preserve source fidelity
- avoid duplicates
- keep units concise and self-contained
- prefer proposition-level units over isolated noun or category fragments
- each unit should correspond to a proposition, claim, method, or observation explicitly stated in the text
- prefer fewer, semantically complete units over many small fragments
- if one clause states a condition, dependency, requirement, effect, or consequence of another clause, extract them as separate units when they can support a meaningful link
- do not collapse two linked propositions into one concept node when their relationship is important to the source meaning
- keep units grounded in the source text rather than general definitions or outside knowledge
- do not create a separate unit for every member of a list unless each item is independently elaborated in the source text
- do not reintroduce ontology expansion from lists or typed enumerations
- if a sentence states that one concept has several possible types, prefer one unit capturing that typed-schema statement rather than one node per type
- prefer one higher-level unit for a typed list when that better matches the source structure
- avoid dictionary-style descriptions that introduce outside knowledge or background explanation
- keep `description` tightly grounded in the source paragraph rather than expanding beyond it
- return JSON only
- emit a top-level `units` array compatible with the extraction schema
- every unit must include `unit_id`, `unit_type`, `canonical_text`, `label`, `description`, and `source_span`
- preserve `canonical_text`, `unit_type`, `label`, `description`, and `source_span`
- `unit_type` must be one of: `concept`, `entity`, `observation`, `method`, `claim`
- `canonical_text` should be the normalized text form of the unit
- unit IDs must be unique within the document
