# Semantica Edge

Model-agnostic semantic wiki pipeline for edge-oriented knowledge construction.

## Scope
- Ingest raw research documents
- Extract atomic semantic units
- Infer typed semantic links
- Build a graph/topology substrate
- Generate wiki pages from structured artifacts
- Compare GPT and Qwen backends with reproducible outputs

## Repository layout
- `configs/`: runtime and experiment configuration files
- `data/raw/`: immutable source documents
- `data/processed/`: normalized and intermediate artifacts
- `data/benchmarks/`: benchmark fixtures and evaluation datasets
- `wiki/`: generated or curated wiki artifacts
- `workspace/`: local working area for iterative development
- `src/`: application source code
- `scripts/`: command-line entrypoints
- `outputs/gpt/`: GPT-specific experiment outputs
- `outputs/qwen/`: Qwen-specific experiment outputs
- `tests/`: test suite
- `docs/`: project documentation

## Quick start
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_experiment.py --backend gpt --input data/raw
```

## Design constraints
- Backend-specific code lives only in `src/backends/`
- Prompts are stored as markdown in `src/prompts/`
- Structured outputs are validated through explicit schemas
- Evaluation logic remains separate from the core pipeline
