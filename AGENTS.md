## Project purpose
This repository builds a model-agnostic semantic wiki pipeline that:
1. ingests raw research documents,
2. extracts atomic semantic units,
3. infers typed links,
4. builds a graph substrate,
5. writes structured wiki pages,
6. compares GPT and Qwen backends.

## Rules
- Keep backend-specific logic only inside `src/backends/`.
- Keep prompts as markdown files under `src/prompts/`.
- Keep schemas explicit and strict.
- Do not hardcode prompt strings inside Python unless unavoidable.
- All experiment outputs must be saved under `outputs/gpt/` or `outputs/qwen/`.
- Keep evaluation code separate from pipeline code.
- Prefer small, testable functions.
- Do not introduce notebook-only logic into the main pipeline.

## Coding style
- Python 3.11+
- type hints required
- docstrings for public functions
- no silent exception swallowing
- logging over print in library code

## Reproducibility
- save configs with outputs
- keep raw data immutable
- separate intermediate artifacts from final artifacts
