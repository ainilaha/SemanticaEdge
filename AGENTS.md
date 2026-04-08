## Project purpose
This repository builds a model-agnostic semantic substrate system that:
1. ingests raw documents,
2. extracts proposition-centered semantic units,
3. infers typed semantic relations,
4. constructs per-document graphs,
5. merges them into a global canonical graph,
6. accumulates provenance (evidence) over time,
7. supports analysis, visualization, and backend comparison (GPT vs Qwen).

The system is designed to study **stability, reuse, and convergence** of LLM-generated structured knowledge.

---

## Core design principles

### 1. Separation of concerns
The pipeline must be logically separated into stages:

- extraction (units)
- linking (relations)
- document graph construction
- global graph merge
- provenance/evidence accumulation
- evaluation and plotting

Do NOT mix responsibilities across modules.

---

### 2. Canonical vs provenance representation
- The **canonical graph** represents unique semantic entities and relations.
- The **provenance layer** stores repeated evidence, sources, and edge instances.
- Avoid mixing semantic structure with duplicated evidence.

---

### 3. Deterministic behavior
- Prefer deterministic decoding (temperature=0) for experiments.
- All normalization and merging must be deterministic.
- Repeated runs on identical input should converge (fixed-point behavior).

---

### 4. Explicit schemas
- All artifacts must conform to strict schemas.
- Do not allow implicit or loosely structured outputs.
- Validation must fail loudly.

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

## Repository rules

### Structure
- Backend-specific logic ONLY in `src/backends/`
- Prompts ONLY in `src/prompts/`
- Schemas ONLY in `src/schemas/`
- Graph logic ONLY in `src/graph/`
- Pipeline orchestration ONLY in `src/pipeline/`
- Evaluation and plotting ONLY in `src/evaluation/` or `scripts/`

---

### Outputs
- All outputs must be written under:
  - `outputs/qwen/`
  - `outputs/gpt/`
- Each document must have its own folder
- Global artifacts must be clearly separated:
  - `global_graph.json`
  - summary files
  - plots

---

### Reproducibility
- Save config snapshot with every run
- Keep raw inputs immutable
- Store intermediate artifacts:
  - raw model outputs
  - normalized outputs
  - repaired outputs
- Never overwrite outputs silently

---

### Coding style
- Python 3.11+
- Type hints required
- Docstrings for public functions
- No silent exception handling
- Use logging instead of print (except scripts)

---

## Experimental focus

This project prioritizes **structural properties**, not task performance.

Key properties:
- stability under repeated runs
- node reuse vs new node creation
- convergence (fixed-point behavior)
- semantic consistency of relations
- balanced unit-type distribution

---

## What NOT to do

- Do NOT optimize for prompt cleverness alone
- Do NOT mix evaluation logic into pipeline
- Do NOT introduce unnecessary abstractions or frameworks
- Do NOT rely on embeddings or fuzzy matching (yet)
- Do NOT treat this as a generic RAG system

---

## Current priorities

- improve canonical representation quality
- reduce semantic duplication
- separate canonical graph vs provenance graph
- strengthen evaluation at scale
- enable controlled backend comparison (Qwen vs GPT)

---

## Long-term goal

Transform this system from a prototype pipeline into a **stable, reusable semantic substrate engine** that:
- converges under repeated processing
- supports incremental updates
- enables efficient knowledge reuse
- provides a foundation for downstream reasoning systems
