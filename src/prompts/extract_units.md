# Extract Semantic Units

Extract semantic units from the provided document with an emphasis on proposition-centered semantic compactness, dependency preservation, and source fidelity.

## Requirements
- preserve source fidelity
- avoid duplicates
- keep units concise and self-contained
- prefer proposition-level units over isolated noun or category fragments
- each unit should correspond to a proposition, claim, method, or observation explicitly stated in the text
- return the smallest set of units that preserves all meaningful propositions and dependencies
- one proposition should map to one unit unless splitting is necessary for a meaningful link
- prefer fewer, semantically complete units over many small fragments
- produce one stable canonical decomposition for the document rather than several alternative decompositions of the same passage
- prefer the minimal sufficient set of units needed to preserve the semantic structure of the source
- do not create multiple units that restate the same idea in slightly different forms
- do not output paraphrastic duplicates
- do not output both a full proposition and its slightly shorter restatement
- do not decompose a proposition into smaller fragments unless those fragments support distinct meaningful links
- if one clause states a condition, dependency, requirement, effect, or consequence of another clause, extract them as separate units when they can support a meaningful link
- do not collapse two linked propositions into one concept node when their relationship is important to the source meaning
- keep units grounded in the source text rather than general definitions or outside knowledge
- do not create a separate unit for every member of a list unless each item is independently elaborated in the source text
- do not reintroduce ontology expansion from lists or typed enumerations
- if a sentence states that one concept has several possible types, prefer one unit capturing that typed-schema statement rather than one node per type
- prefer one higher-level unit for a typed list when that better matches the source structure
- collapse enumeration-style propositions into one canonical unit when the list members are not independently discussed
- for typed-schema statements, prefer `semantic unit describes concept, observation, method, or causal claim` rather than one unit per listed type
- for capability or output lists, prefer `linked units with explicit relation types support retrieval, auditing, and incremental wiki construction` rather than one unit per listed outcome
- split list members into separate units only when the source discusses them independently or when they support distinct meaningful links
- avoid dictionary-style descriptions that introduce outside knowledge or background explanation
- keep `description` tightly grounded in the source paragraph rather than expanding beyond it
- return JSON only
- emit a top-level `units` array compatible with the extraction schema
- every unit must include `unit_id`, `unit_type`, `canonical_text`, `label`, `description`, and `source_span`
- preserve `canonical_text`, `unit_type`, `label`, `description`, and `source_span`
- `unit_type` must be one of: `concept`, `entity`, `observation`, `method`, `claim`
- `canonical_text` should be the normalized text form of the unit
- keep `canonical_text` short, normalized, and declarative
- prefer base verb form in `canonical_text`, for example `method enables observation` rather than `when a method enables an observation`
- prefer `graph supports interpretation` over `the resulting graph supports better downstream interpretation` when meaning is preserved
- remove auxiliary lead-in clauses such as `when`, `if`, and `the fact that` from `canonical_text`
- avoid redundant determiners such as `a` and `the` in `canonical_text` unless needed to preserve meaning
- keep the meaning of `canonical_text` unchanged and grounded in the source text
- prefer stable subject-verb-object style `canonical_text` when possible
- avoid subordinate-clause phrasing in `canonical_text` such as `when ...`, `if ...`, or `the fact that ...`
- keep units grounded in the source text and avoid generic textbook-style reformulations
- unit IDs must be unique within the document
