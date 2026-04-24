## Project purpose
This repository builds a model-agnostic semantic substrate system that:
1. ingests raw documents,
2. extracts proposition-centered semantic units,
3. infers typed semantic relations,
4. constructs per-document graphs,
5. updates a persistent global substrate,
6. separates canonical semantic structure from provenance evidence,
7. supports controlled evaluation, visualization, and backend comparison.

The system is designed to study **stability, reuse, convergence, and semantic compression** of LLM-generated structured knowledge.

---

## Core design principles

### 1. Separation of concerns
The pipeline must be logically separated into stages:

- extraction (units)
- linking (relations)
- document graph construction
- substrate update / merge
- provenance / evidence accumulation
- evaluation and plotting

Do NOT mix responsibilities across modules.

---

### 2. Canonical vs provenance representation (STRICT)
- The **canonical graph** represents unique semantic entities and relations.
- The **provenance layer** stores repeated evidence, sources, and document-level edge instances.
- Canonical structure must remain compact even when provenance grows.
- Avoid mixing semantic structure with duplicated evidence.
- Do NOT encode documentary support directly as duplicated canonical edges.

---

### 3. Deterministic behavior
- Prefer deterministic decoding (temperature=0) for experiments.
- All normalization and merging must be deterministic.
- Repeated runs on identical input should converge (fixed-point behavior).
- Reuse and edge insertion behavior must be reproducible across runs.

---

### 4. Explicit schemas
- All artifacts must conform to strict schemas.
- Do not allow implicit or loosely structured outputs.
- Validation must fail loudly.
- Baseline modes must also emit schema-valid artifacts.

---

### 5. Prompt discipline
- Prompts live in `src/prompts/` only.
- Prompts must enforce:
  - proposition-centered extraction
  - canonical text consistency
  - minimal sufficient decomposition
  - controlled relation ontology
- Do NOT hardcode prompts in Python.

---

### 6. Substrate update modes
The system supports multiple substrate update strategies:

- **canonical mode** (default):
  - deterministic canonicalization
  - node reuse
  - canonical edge deduplication
  - semantic compression

- **append-only mode** (baseline):
  - no node reuse
  - no canonical edge deduplication
  - accumulative graph construction only

All experiments must explicitly track the update mode.
Outputs from different modes MUST remain isolated.

---

### 7. Baseline discipline
All core experiments must include at least one baseline:

- **append-only substrate** (no canonical reuse)

Baselines must:
- use the same extraction and linking stages as canonical mode,
- differ only in substrate update behavior,
- write outputs to separate directories,
- remain directly comparable at the summary and plotting level.

Synthetic baselines derived only for visualization are acceptable as interim diagnostics, but true rerun baselines are required for evaluation claims.

---

### 8. Theoretical properties (target behavior)
The semantic substrate is expected to exhibit:

- **convergence**: repeated processing of equivalent inputs yields few or no new canonical nodes
- **compression**: many document-level units map to fewer canonical nodes
- **separation**: provenance can grow while canonical structure remains compact
- **phase transition**: early expansion followed by reuse-dominated updates

These properties should guide both implementation and evaluation.

---

## Repository rules

### Structure
- Backend-specific logic ONLY in `src/backends/`
- Prompts ONLY in `src/prompts/`
- Schemas ONLY in `src/schemas/`
- Graph logic ONLY in `src/graph/`
- Global merge / substrate update logic ONLY in its dedicated update modules
- Pipeline orchestration ONLY in `src/pipeline/`
- Evaluation and plotting ONLY in `src/evaluation/` or `scripts/`

---

### Outputs
- All outputs must be written under model-first hierarchical roots, for example:
  - `outputs/qwen-max/canonical_full/`
  - `outputs/qwen-max/canonical_weak/`
  - `outputs/qwen-max/append_only/`
  - `outputs/qwen-max/compact_prompt/`
  - `outputs/gpt-5.2/canonical_full/`
  - `outputs/gpt-5.2/comparisons/prompt_mode_compare/`
- Each document must have its own folder.
- Global artifacts must be clearly separated, e.g.:
  - canonical graph files
  - provenance files
  - summary files
  - plots
- Never mix canonical and baseline artifacts in the same run directory.

---

### Reproducibility
- Save config snapshot with every run.
- Keep raw inputs immutable.
- Store intermediate artifacts:
  - raw model outputs
  - normalized outputs
  - repaired outputs
- Never overwrite outputs silently.
- Experimental summaries must record backend, dataset, repeat count, and update mode.

---

### Coding style
- Python 3.11+
- Type hints required
- Docstrings for public functions
- No silent exception handling
- Use logging instead of print (except scripts)
- Refactor plotting and evaluation code when complexity grows; do not let diagnostic scripts become monolithic.

---

## Experimental focus

This project prioritizes **structural and comparative properties**, not downstream task performance.

Key properties:
- stability under repeated runs
- node reuse vs new node creation
- convergence (fixed-point behavior)
- semantic consistency of relations
- balanced unit-type distribution
- compactness relative to append-only accumulation
- separation of canonical structure from provenance accumulation
- group-level robustness under controlled variation

---

## Controlled evaluation corpus

The controlled corpus is organized into groups:

- `group_a_core`: canonical concepts and anchor relations
- `group_b_paraphrase`: semantically equivalent content with structural and lexical variation
- `group_c_updates`: partial reuse plus small new information
- `group_d_boundary`: semantically close but not always mergeable cases

All evaluation should report results both:
- globally
- per group

---

## What NOT to do

- Do NOT optimize for prompt cleverness alone
- Do NOT mix evaluation logic into pipeline stages
- Do NOT introduce unnecessary abstractions or frameworks
- Do NOT rely on embeddings or fuzzy matching (yet)
- Do NOT treat this as a generic RAG system
- Do NOT claim baseline superiority from synthetic proxy curves alone when a true rerun baseline is feasible

---

## Current priorities

- implement and validate true append-only baseline mode
- quantify canonical vs baseline compactness
- improve canonicalization robustness on paraphrase and boundary cases
- add ablations for normalization / alias handling / provenance separation
- perform manual audit of merge correctness
- strengthen results writing around convergence, reuse, and phase transition
- prepare backend comparison (Qwen vs GPT) only after mechanism-level evaluation is stable

---

## Long-term goal

Transform this system from a prototype pipeline into a **stable, reusable semantic substrate engine** that:
- converges under repeated processing
- supports incremental updates
- separates semantic structure from evidence
- enables efficient knowledge reuse
- supports rigorous comparative evaluation
- provides a foundation for downstream reasoning systems
