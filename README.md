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
├── configs/        # experiment configuration
├── data/           # input and benchmark data
├── src/
│   ├── backends/   # Qwen, GPT adapters
│   ├── prompts/    # LLM prompts (markdown)
│   ├── schemas/    # strict data models
│   ├── pipeline/   # extraction + linking logic
│   ├── graph/      # graph construction + metrics
│   └── evaluation/ # comparison tools
├── outputs/        # experiment results (per backend)
├── scripts/        # entrypoints
├── workspace/      # intermediate artifacts
└── AGENTS.md       # Codex / agent rules
```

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

Run the pipeline:

```bash
python3 scripts/run_experiment.py --backend qwen --input data/raw/samples/sample1.txt
```

If your key belongs to another region, override the endpoint first:

```bash
export DASHSCOPE_BASE_URL="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
```

## Output Layout
A Qwen run writes artifacts under `outputs/qwen/<document_id>/`:
- `units.json`: validated semantic units
- `links.json`: validated typed links
- `graph.json`: serialized graph artifact
- `document.json`: combined document-level artifact
- `config_snapshot.json`: saved run configuration
- `extract_units_raw.json`: raw backend response for extraction
- `infer_links_raw.json`: raw backend response for link inference
- `units_repaired_raw.json` or `links_repaired_raw.json`: repair-call outputs when needed

## Design Constraints
- Backend-specific code stays in `src/backends/`
- Prompts stay in `src/prompts/`
- Structured outputs are validated against explicit schemas
- Evaluation code stays separate from pipeline code
- Backend outputs are stored separately for reproducibility

## Testing
Run local tests with:

```bash
python3 -m pytest tests/test_qwen_backend.py tests/test_graph_builder.py
```
