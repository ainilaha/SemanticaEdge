# Semantica-Edge

Semantica-Edge builds a model-agnostic semantic pipeline that turns raw text into validated semantic units, typed links, and graph artifacts.

## Pipeline
Raw text -> semantic units -> typed links -> graph substrate

The pipeline is backend-agnostic. Backend-specific logic stays in `src/backends/`, while prompts, schemas, and graph construction remain shared.

## Current Status
- Qwen backend is implemented and working
- GPT backend remains a placeholder mock backend
- Outputs are saved per backend for reproducibility

## Repository Structure
```text
semantica-edge/
├── configs/             # experiment configuration
├── data/                # input and benchmark data
├── docs/                # architecture and artifact docs
├── outputs/             # experiment results (per backend)
├── scripts/             # CLI entrypoints
├── src/
│   ├── backends/        # provider-specific adapters
│   ├── extraction/      # extraction stage orchestration
│   ├── linking/         # link inference stage orchestration
│   ├── document_graph/  # per-document graph build and export
│   ├── global_merge/    # backend-specific global graph merge
│   ├── provenance/      # edge evidence helpers
│   ├── prompts/         # LLM prompts (markdown)
│   ├── schemas/         # strict data models
│   ├── graph/           # graph compatibility wrappers and validation
│   ├── pipeline/        # top-level pipeline runner
│   ├── ingest/          # document loading
│   ├── evaluation/      # comparison tools
│   └── utils/           # config and filesystem helpers
├── tests/               # local test suite
├── workspace/           # intermediate artifacts
├── AGENTS.md            # Codex / agent rules
├── README.md
└── requirements.txt
```

Pipeline flow:

```text
document -> extraction -> linking -> document graph -> global merge
```

Architecture details:
- [docs/architecture.md](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/docs/architecture.md)
- [docs/output_format.md](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/docs/output_format.md)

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
- `temperature` is kept low for deterministic behavior
- `max_retries` controls bounded JSON repair retries after schema validation failures
- `data_root` is a convenience path; the script still accepts an explicit `--input`

## Qwen Backend
The Qwen backend uses the official OpenAI-compatible DashScope client pattern.

Environment variables:
- `DASHSCOPE_API_KEY`: required
- `DASHSCOPE_BASE_URL`: optional region override
- `DASHSCOPE_TIMEOUT_SECONDS`: optional request timeout override

Default region:
- Beijing: `https://dashscope.aliyuncs.com/compatible-mode/v1`

Other supported endpoints:
- US Virginia: `https://dashscope-us.aliyuncs.com/compatible-mode/v1`
- Singapore: `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`

If you get `401 Unauthorized`, check:
- the API key is correct
- the key matches the selected DashScope region endpoint

## Quick Start
Install dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set your API key:

```bash
export DASHSCOPE_API_KEY="your-key"
```

If your key belongs to another region, override the endpoint first:

```bash
export DASHSCOPE_BASE_URL="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
```

## Run Commands
Run one sample:

```bash
python3 scripts/run_experiment.py --backend qwen --input data/raw/samples/sample1.txt
```

Run the controlled evaluation corpus:

```bash
python3 scripts/run_experiment.py --backend qwen --dataset controlled
```

Run repeated passes on the controlled corpus:

```bash
python3 scripts/run_experiment.py --backend qwen --dataset controlled --repeat 2
```

Run the compact prompt variant:

```bash
python3 scripts/run_experiment.py --backend qwen --dataset controlled --repeat 2 --prompt-mode compact
```

Run the true append-only baseline on the controlled corpus:

```bash
python3 scripts/run_experiment.py --backend qwen --dataset controlled --repeat 2 --merge-mode append_only
```

Run the weak canonicalization ablation:

```bash
python3 scripts/run_experiment.py --backend qwen --dataset controlled --repeat 2 --canonicalization-mode weak
```

Compare full vs compact prompts on a small controlled subset:

```bash
python3 scripts/compare_prompt_modes.py --backend qwen --dataset controlled --limit 4 --repeat 1
```

Inspect raw and assembled prompts before running the backend:

```bash
python3 scripts/inspect_prompts.py --assembled --input data/raw/samples/sample1.txt --threshold-tokens 500
```

Use a longer timeout for controlled batch runs if needed:

```bash
export DASHSCOPE_TIMEOUT_SECONDS=300
python3 scripts/run_experiment.py --backend qwen --dataset controlled --repeat 2
```

Use a custom config or output root:

```bash
python3 scripts/run_experiment.py --config configs/default.yaml --output-root outputs --backend qwen --dataset controlled --repeat 2
```

Generate diagnostic and comparison plots from canonical and append-only summaries:

```bash
python3 scripts/plot_diagnostics.py \
  --summary outputs/qwen/summary.json \
  --append-summary outputs/qwen_append_only/summary.json
```

## Output Layout
A Qwen run writes artifacts under `outputs/qwen/<document_id>/`:
- `document.json`: combined document-level artifact
- `extract_units_raw.json`: raw backend response for extraction
- `infer_links_raw.json`: raw backend response for link inference
- `units.json`: validated semantic units
- `links.json`: validated typed links
- `graph.json`: serialized graph artifact
- `config_snapshot.json`: saved run configuration
- `extraction_consistency_debug.json`: within-document deduplication and enumeration-collapse diagnostics
- `global_merge_debug.json`: global node-reuse diagnostics
- `units_repaired_raw.json` or `links_repaired_raw.json`: repair-call outputs when needed

Batch and global artifacts:
- `outputs/qwen/summary.json`: combined batch summary
- `outputs/qwen/global_graph.json`: backend-specific global graph
- `outputs/qwen/global_canonical_graph.json`: canonical semantic graph without duplicate semantic edges
- `outputs/qwen/global_provenance.json`: provenance records for repeated support
- `outputs/qwen/global_canonical_consolidation_debug.json`: canonical-node consolidation diagnostics
- `outputs/qwen/figures/*.pdf`: publication-oriented diagnostic and comparison plots

Prompt comparison artifacts:
- `outputs/qwen_compact_prompt/summary.json`: compact-prompt run summary in a separate namespace
- `outputs/qwen_prompt_mode_compare/prompt_mode_comparison.json`: full-vs-compact comparison report
- `outputs/qwen_prompt_mode_compare/prompt_mode_comparison.csv`: tabular comparison report

Append-only baseline artifacts:
- `outputs/qwen_append_only/summary.json`: append-only batch summary
- `outputs/qwen_append_only/global_graph.json`: append-only global graph without reuse
- `outputs/qwen_append_only/global_provenance.json`: provenance records tied to append-only node ids
- `outputs/qwen_append_only/<document_id>/`: per-document append-only outputs in a separate namespace

## Design Constraints
- Backend-specific code stays in `src/backends/`
- Prompts stay in `src/prompts/`
- Structured outputs are validated against explicit schemas
- Evaluation code stays separate from pipeline code
- Backend outputs are stored separately for reproducibility

## Testing
Run the focused local test suite with:

```bash
python3 -m pytest tests/test_extraction_consistency.py tests/test_qwen_backend.py tests/test_graph_validation.py tests/test_graph_builder.py tests/test_global_graph.py
```

Or run all tests:

```bash
python3 -m pytest tests
```
