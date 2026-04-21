# Semantica-Edge

Semantica-Edge is a semantic substrate research system. It ingests raw documents, extracts proposition-centered semantic units, infers typed relations, builds per-document graphs, and merges those graphs into a persistent global canonical graph while storing provenance evidence separately. The current experiments evaluate stability, semantic reuse, convergence under repeated processing, and compactness relative to weaker or append-only update strategies.

## Repository Structure

```text
semantica-edge/
├── configs/             # experiment configuration
├── data/                # raw samples, controlled corpus, and benchmark data
├── docs/                # architecture, artifact, and experiment notes
├── outputs/             # experiment results organized by backend and run type
├── scripts/             # CLI entrypoints for runs, comparison, inspection, and plotting
├── src/
│   ├── backends/        # provider-specific adapters, including Qwen and mock GPT
│   ├── extraction/      # semantic-unit extraction and post-processing
│   ├── linking/         # relation inference, normalization, validation, and repair
│   ├── document_graph/  # per-document graph construction and export
│   ├── global_merge/    # canonical and append-only substrate update logic
│   ├── provenance/      # evidence and provenance handling
│   ├── prompts/         # LLM prompts in markdown
│   ├── schemas/         # strict artifact models
│   ├── graph/           # graph compatibility wrappers and validation
│   ├── pipeline/        # top-level orchestration
│   ├── ingest/          # document loading
│   ├── evaluation/      # comparison helpers
│   └── utils/           # config, filesystem, profiling, and output-path helpers
├── tests/               # local test suite
├── workspace/           # intermediate artifacts
├── AGENTS.md            # Codex / agent rules
├── README.md
└── requirements.txt
```

Pipeline flow:

```text
document -> extraction -> linking -> document graph -> global merge -> provenance update
```

Architecture details:
- [docs/architecture.md](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/docs/architecture.md)
- [docs/output_format.md](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/docs/output_format.md)
- [docs/EXPERIMENT_STATE.md](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/docs/EXPERIMENT_STATE.md)

## Current Status

- Qwen is the first real backend and uses the OpenAI-compatible DashScope API.
- GPT is still a placeholder/mock backend for local testing; it is not a completed production backend.
- The controlled-corpus mechanism experiments currently focus on Qwen.
- Canonical and append-only outputs are isolated by run condition.

## Current Experiment Modes

- `canonical_full`: default canonical substrate update with full deterministic canonicalization, node reuse, canonical edge deduplication, and full prompts.
- `canonical_weak`: canonical substrate update with intentionally weaker canonicalization to test how much reuse depends on stronger normalization.
- `append_only`: baseline update mode where every extracted unit becomes a new global node and every extracted link becomes a new global edge; reuse is zero by construction.
- `prompt_mode_compare`: derived comparison artifacts for full vs compact prompt runs on a controlled subset.

## Configuration

Default configuration lives in [configs/default.yaml](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/configs/default.yaml):

```yaml
backend: qwen
model_name: qwen-max
temperature: 0.0
max_retries: 2
output_root: outputs
data_root: data/raw/samples
```

Notes:
- `temperature` is kept low for deterministic experiments.
- `max_retries` controls bounded JSON repair attempts after malformed model output.
- CLI flags such as `--dataset`, `--merge-mode`, `--canonicalization-mode`, and `--prompt-mode` override the relevant defaults.

## Qwen Backend

Environment variables:
- `DASHSCOPE_API_KEY`: required for Qwen runs
- `DASHSCOPE_BASE_URL`: optional region override
- `DASHSCOPE_TIMEOUT_SECONDS`: optional request timeout override

Default endpoint:
- Beijing: `https://dashscope.aliyuncs.com/compatible-mode/v1`

Other common endpoints:
- US Virginia: `https://dashscope-us.aliyuncs.com/compatible-mode/v1`
- Singapore: `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`

If Qwen returns `401 Unauthorized`, check that the API key is valid and that the key belongs to the selected DashScope region.

## Quick Start

Install dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set the Qwen API key:

```bash
export DASHSCOPE_API_KEY="your-key"
```

Optionally select a non-default DashScope region:

```bash
export DASHSCOPE_BASE_URL="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
```

For longer controlled-corpus runs, use a longer timeout:

```bash
export DASHSCOPE_TIMEOUT_SECONDS=300
```

## Main Run Commands

Full canonical:

```bash
python3 scripts/run_experiment.py --backend qwen --dataset controlled --repeat 2 --merge-mode canonical --canonicalization-mode full --prompt-mode full
```

Weak canonical:

```bash
python3 scripts/run_experiment.py --backend qwen --dataset controlled --repeat 2 --merge-mode canonical --canonicalization-mode weak --prompt-mode full
```

Append-only baseline:

```bash
python3 scripts/run_experiment.py --backend qwen --dataset controlled --repeat 2 --merge-mode append_only --prompt-mode full
```

Prompt-mode comparison:

```bash
python3 scripts/compare_prompt_modes.py --backend qwen --dataset controlled --limit 4 --repeat 1
```

Run one explicit input file when debugging:

```bash
python3 scripts/run_experiment.py --backend qwen --input data/raw/samples/sample1.txt --merge-mode canonical --canonicalization-mode full --prompt-mode full
```

Inspect raw and assembled prompts before calling the backend:

```bash
python3 scripts/inspect_prompts.py --assembled --input data/raw/samples/sample1.txt --threshold-tokens 500
```

Generate the current paper-oriented comparison figures from full, weak, and append-only summaries:

```bash
python3 scripts/plot_experiments.py \
  --full-summary outputs/qwen/canonical_full/summary.json \
  --weak-summary outputs/qwen/canonical_weak/summary.json \
  --append-summary outputs/qwen/append_only/summary.json \
  --output-dir outputs/figures
```

## Experiment Outputs

Run artifacts are organized by backend and condition, with derived figures written to a shared figure directory:

```text
outputs/
  <backend>/
    canonical_full/
    canonical_weak/
    append_only/
    compact_prompt/
    comparisons/
      prompt_mode_compare/
  figures/
    main/
    supplementary/
```

Meaning:
- `<backend>/<condition>/` contains actual experiment executions.
- `comparisons/` contains derived comparison artifacts.
- `canonical_full/` contains canonical merge runs with full canonicalization and full prompts.
- `canonical_weak/` contains canonical merge runs with weak canonicalization.
- `append_only/` contains the append-only baseline with no node reuse or canonical edge deduplication.
- `compact_prompt/` contains canonical full runs that use compact extraction/linking prompts.
- `comparisons/prompt_mode_compare/` contains full-vs-compact prompt comparison reports.
- `figures/main/` contains the current main-paper figures and CSV tables.
- `figures/supplementary/` contains secondary diagnostic figures.

A Qwen canonical-full run writes per-document artifacts under:

```text
outputs/qwen/canonical_full/<document_id>/
```

Common per-document artifacts:
- `document.json`: combined document-level artifact
- `extract_units_raw.json`: raw extraction backend response
- `infer_links_raw.json`: raw linking backend response
- `units.json`: validated semantic units
- `links.json`: validated typed links
- `graph.json`: document graph artifact
- `config_snapshot.json`: per-document configuration snapshot
- `extraction_consistency_debug.json`: deduplication and enumeration-collapse diagnostics
- `global_merge_debug.json`: global node-reuse diagnostics
- `units_repaired_raw.json` or `links_repaired_raw.json`: repair-call outputs when repair was needed

Common run-level artifacts:
- `summary.json`: batch summary
- `config_snapshot.json`: run-level configuration snapshot
- `global_graph.json`: backend/mode-specific global graph
- `global_canonical_graph.json`: canonical semantic graph without duplicate semantic edges, when applicable
- `global_provenance.json`: provenance records for repeated evidence
- `global_canonical_consolidation_debug.json`: canonical-node consolidation diagnostics, when applicable
- `prompt_profile.csv`: per-backend-call latency and prompt/response size records
- `prompt_profile_summary.json`: aggregate profiling metrics
- paper-oriented figures and CSV exports are written under `outputs/figures/main/` and `outputs/figures/supplementary/`

## Controlled Dataset

The controlled evaluation corpus lives under:

```text
data/raw/controlled_corpus/
```

It is backend-agnostic and shared across Qwen, GPT, and future backends. The corpus is organized into four groups:

- `core`: anchor documents that introduce base semantic-substrate concepts and relations.
- `paraphrase`: semantically equivalent content with different syntax and wording; tests reuse under paraphrase variation.
- `update`: documents that partially reuse existing concepts while adding small new information; tests incremental update behavior.
- `boundary`: semantically close but not always mergeable cases; tests selectivity and over-merge risk.

The manifest is stored at:

```text
data/raw/controlled_corpus/manifest.json
```

## Evaluation

The main experimental questions are:
- Does the substrate converge under repeated processing of the same controlled corpus?
- Does full canonicalization increase reuse and graph compactness relative to append-only construction?
- Does weak canonicalization reduce reuse relative to full canonicalization?
- Do paraphrase cases benefit from canonicalization more than boundary cases?
- Can provenance continue accumulating while canonical structure grows more slowly?

Primary comparison conditions:
- full canonical vs weak canonical vs append-only baseline
- group-level behavior across core, paraphrase, update, and boundary documents
- repeated-pass behavior from pass 1 to pass 2

## Profiling and Prompt Analysis

The LLM pipeline records prompt/response profiling for backend calls:
- `prompt_profile.csv`
- `prompt_profile_summary.json`
- latency per call
- estimated prompt tokens
- estimated response tokens
- repair-call counts when applicable

Token counts are estimates unless a tokenizer-specific counter is available; fields are named `prompt_tokens_est` and `response_tokens_est` for that reason.

Inspect prompt templates and assembled prompts with:

```bash
python3 scripts/inspect_prompts.py --assembled --input data/raw/samples/sample1.txt --threshold-tokens 500
```

Compare full vs compact prompt mode on a small controlled subset with:

```bash
python3 scripts/compare_prompt_modes.py --backend qwen --dataset controlled --limit 4 --repeat 1
```

## Testing

Run all tests:

```bash
python3 -m pytest tests
```

Run focused tests for graph/update behavior and output routing:

```bash
python3 -m pytest tests/test_global_graph.py tests/test_output_paths.py tests/test_backend_profiling.py tests/test_prompt_modes.py
```

## Design Constraints

- Backend-specific code stays in `src/backends/`.
- Prompts stay in `src/prompts/`.
- Structured outputs are validated against explicit schemas.
- Canonical graph structure is kept separate from provenance evidence.
- Evaluation and plotting code stays separate from pipeline stages.
- Different backends and experiment modes write to isolated output directories.
- Embeddings and fuzzy matching are not part of the current canonicalization mechanism.
