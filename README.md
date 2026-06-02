# Semantica-Edge

Semantica-Edge is a semantic substrate research system. It ingests raw documents, extracts proposition-centered semantic units, infers typed relations, builds per-document graphs, and merges those graphs into a persistent global canonical graph while storing provenance evidence separately. The current experiments evaluate stability, semantic reuse, convergence under repeated processing, and compactness relative to weaker or append-only update strategies.

## Repository Structure

```text
semantica-edge/
├── configs/             # experiment configuration
├── data/                # raw samples, controlled corpus, and benchmark data
├── docs/                # architecture, artifact, and experiment notes
├── outputs/             # experiment results organized by model and condition
├── scripts/             # CLI entrypoints for runs, comparison, inspection, and plotting
├── src/
│   ├── backends/        # provider-specific adapters, including Qwen and GPT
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

- Qwen uses the OpenAI-compatible DashScope API.
- GPT uses the OpenAI Python SDK and can run through the same experiment pipeline.
- The controlled-corpus mechanism experiments compare full canonicalization, weak canonicalization, and append-only construction.
- Canonical, weak-canonical, append-only, and prompt-mode outputs are isolated by run condition.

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

## Backend Setup

Qwen environment variables:

- `DASHSCOPE_API_KEY`: required for Qwen runs
- `QWEN_MODEL`: optional model override, for example `qwen-max` or `qwen-plus`
- `DASHSCOPE_BASE_URL`: optional region override
- `DASHSCOPE_TIMEOUT_SECONDS`: optional request timeout override

Qwen default endpoint:
- Beijing: `https://dashscope.aliyuncs.com/compatible-mode/v1`

Other common endpoints:
- US Virginia: `https://dashscope-us.aliyuncs.com/compatible-mode/v1`
- Singapore: `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`

If Qwen returns `401 Unauthorized`, check that the API key is valid and that the key belongs to the selected DashScope region.

Qwen model selection priority is: explicit `--model-name`, then `QWEN_MODEL`, then `qwen-max`.

GPT environment variable:

- `OPENAI_API_KEY`: required for GPT runs
- `OPENAI_MODEL`: optional model override, for example `gpt-5.2` or `gpt-4o`

When `--backend gpt` is used with the default Qwen config, the backend factory uses `OPENAI_MODEL` when set and otherwise defaults to `gpt-5.2`. You can also override the model with `--model-name`.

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

Optionally select a Qwen model:

```bash
export QWEN_MODEL=qwen-plus
```

Set the OpenAI API key for GPT:

```bash
export OPENAI_API_KEY="your-key"
```

Optionally select a non-default DashScope region:

```bash
export DASHSCOPE_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
```

For Qwen controlled-corpus runs, set a longer timeout before running experiments. Qwen calls can be slow enough that the default HTTP timeout may interrupt valid runs:

```bash
export DASHSCOPE_TIMEOUT_SECONDS=600
```

## Main Run Commands

Run all core conditions for Qwen:

```bash
export QWEN_MODEL=qwen-max
export DASHSCOPE_TIMEOUT_SECONDS=600
python3 scripts/run_experiment.py \
  --backend qwen \
  --dataset controlled \
  --repeat 2 \
  --prompt-mode full \
  --all-conditions
```

Run all core conditions for GPT:

```bash
export OPENAI_MODEL=gpt-5.2
python3 scripts/run_experiment.py \
  --backend gpt \
  --dataset controlled \
  --repeat 2 \
  --prompt-mode full \
  --all-conditions
```

Run one condition explicitly when debugging:

```bash
python3 scripts/run_experiment.py \
  --backend qwen \
  --dataset controlled \
  --repeat 2 \
  --merge-mode canonical \
  --canonicalization-mode full \
  --prompt-mode full
```

Run one explicit input file:

```bash
python3 scripts/run_experiment.py \
  --backend gpt \
  --input data/raw/samples/sample1.txt \
  --merge-mode canonical \
  --canonicalization-mode full \
  --prompt-mode full
```

Compare full vs compact prompts on a small controlled subset:

```bash
python3 scripts/compare_prompt_modes.py \
  --backend qwen \
  --dataset controlled \
  --limit 4 \
  --repeat 1
```

## Plotting

Generate within-model structural comparison figures for Qwen:

```bash
python3 scripts/plot_experiments.py \
  --full-summary outputs/qwen-max/canonical_full/summary.json \
  --weak-summary outputs/qwen-max/canonical_weak/summary.json \
  --append-summary outputs/qwen-max/append_only/summary.json \
  --output-dir outputs/figures
```

Generate within-model structural comparison figures for GPT after running `--all-conditions`:

```bash
python3 scripts/plot_experiments.py \
  --full-summary outputs/gpt-5.2/canonical_full/summary.json \
  --weak-summary outputs/gpt-5.2/canonical_weak/summary.json \
  --append-summary outputs/gpt-5.2/append_only/summary.json \
  --output-dir outputs/figures
```

The plotting command writes fixed figure filenames. Use a separate `--output-dir` when you want to keep Qwen and GPT figures side by side.

Run the query-side amortization workload for GPT after `append_only`, `canonical_weak`, and `canonical_full` substrate outputs exist:

```bash
python3 scripts/run_query_workload.py \
  --backend gpt \
  --substrate-dir outputs/gpt-5.2/canonical_full \
  --append-substrate-dir outputs/gpt-5.2/append_only \
  --weak-substrate-dir outputs/gpt-5.2/canonical_weak \
  --workload data/raw/controlled_corpus/query_workload.json \
  --output-dir outputs/query_workload \
  --repeat-queries 100 \
  --overwrite
```

Generate the default query-side figures:

```bash
python3 scripts/plot_query_amortization.py \
  --results-csv outputs/query_workload/query_results.csv \
  --summary-json outputs/query_workload/query_summary.json \
  --output-dir outputs/figures/query_amortization \
  --overwrite
```

The default query-side figure set is:
- `outputs/figures/query_amortization/query_tokens_by_method.pdf`
- `outputs/figures/query_amortization/cumulative_amortization_cost.pdf`
- `outputs/figures/query_amortization/amortized_cost_per_query.pdf`

Optional diagnostics are disabled by default. Add `--include-quality-plots` to generate `quality_bar.pdf`, or `--include-diagnostics` to generate non-main diagnostic plots such as `cumulative_token_cost.pdf` and `retrieved_items_by_method.pdf` when the retrieved-item counts differ.

Generate cross-model comparison figures after all model conditions have completed:

```bash
python3 scripts/plot_cross_model_results.py \
  --models qwen-max gpt-4o gpt-5.2 \
  --output-root outputs \
  --output-dir outputs/figures/cross_model
```

Generate the cross-model Table 1:

```bash
python3 scripts/make_table1.py \
  --models qwen-max gpt-4o gpt-5.2 \
  --output-root outputs \
  --output-dir outputs/figures/main
```

If a model run contains failed document records and you intentionally want a partial table, use:

```bash
python3 scripts/make_table1.py \
  --models qwen-max gpt-4o gpt-5.2 \
  --output-root outputs \
  --output-dir outputs/figures/main \
  --allow-failed-records
```

The main-paper figure set is:
- `outputs/figures/main/nodes_full_vs_weak_vs_append.pdf`
- `outputs/figures/main/group_reuse_full_vs_weak_vs_append.pdf`
- `outputs/figures/main/node_savings_full_vs_weak.pdf`

Cross-model figures are written under:
- `outputs/figures/cross_model/cross_model_final_nodes.pdf`
- `outputs/figures/cross_model/cross_model_reuse_ratio.pdf`
- `outputs/figures/cross_model/cross_model_node_savings_vs_append.pdf`
- `outputs/figures/cross_model/cross_model_group_reuse_full.pdf`
- `outputs/figures/cross_model/cross_model_node_growth_panels.pdf`

Table 1 outputs are:
- `outputs/figures/main/table1_cross_model_summary.csv`
- `outputs/figures/main/table1_cross_model_summary.tex`

## Experiment Outputs

Run artifacts are organized by model and condition, with derived figures written to a shared figure directory:

```text
outputs/
  <model_name>/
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
- `<model_name>/<condition>/` contains actual experiment executions.
- Model namespaces distinguish runs such as `qwen-max`, `gpt-5.2`, and `gpt-4o`.
- `comparisons/` contains derived comparison artifacts.
- `canonical_full/` contains canonical merge runs with full canonicalization and full prompts.
- `canonical_weak/` contains canonical merge runs with weak canonicalization.
- `append_only/` contains the append-only baseline with no node reuse or canonical edge deduplication.
- `compact_prompt/` contains canonical full runs that use compact extraction/linking prompts.
- `comparisons/prompt_mode_compare/` contains full-vs-compact prompt comparison reports.
- `figures/main/` contains the current structural main-paper figures and CSV tables.
- `figures/supplementary/` contains secondary structural diagnostics.

A canonical-full run writes per-document artifacts under:

```text
outputs/<model_name>/canonical_full/<document_id>/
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
- structural figures and CSV exports are written under `outputs/figures/main/` and `outputs/figures/supplementary/`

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

## Manual Audit

Manual review focuses on merge correctness.

Generate candidate pairs:

```bash
python3 scripts/make_manual_audit_candidates.py
```

Human annotation file:

```text
outputs/figures/main/manual_audit_review.csv
```

Accepted `judgment` values:
- `merge`
- `do_not_merge`

Summarize the annotated audit:

```bash
python3 scripts/summarize_manual_audit.py
```

## Active Scripts

Current paper workflow scripts:
- `scripts/run_experiment.py`: run one condition or all core conditions for one backend/model.
- `scripts/plot_experiments.py`: generate within-model structural figures from full, weak, and append-only summaries.
- `scripts/plot_cross_model_results.py`: generate cross-model structural figures from `qwen-max`, `gpt-4o`, and `gpt-5.2` summaries.
- `scripts/make_table1.py`: create the structural summary table.
- `scripts/make_manual_audit_candidates.py`: generate candidate pairs for merge-correctness review.
- `scripts/summarize_manual_audit.py`: summarize annotated manual audit results.
- `scripts/inspect_prompts.py`: inspect prompt size and structure before backend calls.
- `scripts/compare_prompt_modes.py`: compare full and compact prompt modes on a controlled subset.
- `scripts/visualize_graph.py`: visualize graph artifacts.
- `scripts/ingest_data.py`: ingestion helper.

Development-only or obsolete scripts live under `scripts/deprecated/`.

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
