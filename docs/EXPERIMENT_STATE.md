# Experiment State

## Project Overview
Semantica-Edge is a model-agnostic semantic substrate system for turning raw documents into proposition-centered semantic units, typed semantic relations, per-document graphs, and a global reusable knowledge substrate. The core representation separates a canonical graph of unique semantic nodes and relations from a provenance layer that stores repeated evidence over time, while also supporting a true append-only baseline that disables reuse entirely for scientific comparison.

## Dataset
- Dataset: `controlled_corpus`
- Root: [data/raw/controlled_corpus](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/data/raw/controlled_corpus)
- Manifest: [manifest.json](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/data/raw/controlled_corpus/manifest.json)

Groups:
- `core`: canonical core concepts and relations for the substrate design
- `paraphrase`: semantically equivalent but structurally diverse rewrites to stress-test reuse and canonicalization
- `update`: documents that partially reuse earlier concepts while adding small new information
- `boundary`: semantically close cases that should not always merge, used to test selectivity

## Experiments Completed

### A. Canonical (Full Normalization)
Command:
```bash
python3 scripts/run_experiment.py --backend qwen --dataset controlled --repeat 2
```

Purpose:
- primary semantic substrate condition
- full deterministic canonicalization
- canonical graph plus provenance accumulation

Primary outputs:
- [outputs/qwen/runs/canonical_full](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/outputs/qwen/runs/canonical_full)

### B. Append-Only Baseline
Command:
```bash
python3 scripts/run_experiment.py --backend qwen --dataset controlled --repeat 2 --merge-mode append_only
```

Purpose:
- true baseline with no canonical node reuse
- every extracted unit becomes a fresh global node
- every extracted relation becomes a fresh global edge

Primary outputs:
- [outputs/qwen/runs/append_only](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/outputs/qwen/runs/append_only)

### C. Weak Canonicalization Ablation
Command:
```bash
python3 scripts/run_experiment.py --backend qwen --dataset controlled --repeat 2 --canonicalization-mode weak
```

Purpose:
- isolate the effect of stronger canonicalization logic
- preserve merge/update structure while weakening normalization and canonical-key construction

Primary outputs:
- [outputs/qwen/runs/canonical_weak](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/outputs/qwen/runs/canonical_weak)

### D. Prompt Profiling Enabled
Prompt/response profiling is instrumented for every backend API call.

Per-document artifacts:
- `prompt_profile.csv`
- `prompt_profile_summary.json`

Summary now contains:
- total API calls
- prompt/response character totals
- prompt/response token estimates
- latency totals and means
- repair-call totals

### E. Prompt-Mode Comparison (Full vs Compact)
Command:
```bash
python3 scripts/compare_prompt_modes.py --backend qwen --dataset controlled --limit 4 --repeat 1
```

Purpose:
- compare full prompt variants against compact prompt variants on the same controlled subset
- measure prompt-token reduction, latency impact, repair behavior, and structural outputs

Related code and prompts:
- [scripts/compare_prompt_modes.py](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/scripts/compare_prompt_modes.py)
- [extract_units.md](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/src/prompts/extract_units.md)
- [extract_units_compact.md](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/src/prompts/extract_units_compact.md)
- [infer_links.md](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/src/prompts/infer_links.md)
- [infer_links_compact.md](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/src/prompts/infer_links_compact.md)

## Key Observations
- append-only: zero reuse by design, with effectively linear structural growth
- canonical: reuse emerges across repeated processing and paraphrase/update cases
- weak canonical: intermediate behavior, with partial reuse but weaker convergence than full canonicalization
- Qwen latency is high and should be treated as a first-class profiling target; recent profiling work indicates roughly double-digit seconds per call in live use, often around 15 seconds on average
- prompt length is not obviously the dominant latency factor; compact prompts reduce token load substantially, but network/model latency remains a major component


## Output Layout
```text
outputs/
  <backend>/
    runs/
      canonical_full/
      canonical_weak/
      append_only/
      compact_prompt/
    comparisons/
      prompt_mode_compare/
```

`runs/` contains actual experiment executions. `comparisons/` contains derived comparison artifacts such as full-vs-compact prompt reports.

## Output Locations
- canonical outputs: [outputs/qwen/runs/canonical_full](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/outputs/qwen/runs/canonical_full)
- append-only baseline: [outputs/qwen/runs/append_only](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/outputs/qwen/runs/append_only)
- weak canonicalization ablation: [outputs/qwen/runs/canonical_weak](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/outputs/qwen/runs/canonical_weak)
- figures:
  - [outputs/qwen/runs/canonical_full/figures](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/outputs/qwen/runs/canonical_full/figures)
  - append-only and other mode-specific figures may also be generated under sibling output namespaces when needed

Common artifact families:
- per-document artifacts under `outputs/<backend>/runs/<condition>/<document_id>/`
- run summary under `outputs/<backend>/runs/<condition>/summary.json`
- global graph artifacts under `outputs/<backend>/runs/<condition>/`

## Main Paper Figures
- `canonical_new_vs_reused_nodes.pdf`
- `canonical_growth_and_provenance.pdf`
- `canonical_vs_append_only_nodes.pdf`
- `node_savings_over_time.pdf`
- `group_reuse_ratio_vs_baseline.pdf`

Current figure directory:
- [outputs/qwen/runs/canonical_full/figures](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/outputs/qwen/runs/canonical_full/figures)

## What Is Still Missing (Critical)
- weak vs full vs append comparison analysis at the group level
- lexical baseline for exact-match-only reuse
- manual audit of merge correctness and failure modes
- interpretation of group behavior across core, paraphrase, update, and boundary subsets

## Next Steps (Ordered)
1. Run plot diagnostics across full, weak, and append-only conditions.
2. Analyze paraphrase degradation, boundary selectivity, and update novelty versus reuse.
3. Implement a lexical baseline.
4. Perform a manual audit on 20 to 40 cases.
5. Write the Results section.

## Known Limitations
- no semantic ground-truth evaluation yet
- only one backend, Qwen, has been fully exercised as a real backend path; GPT remains a placeholder mock backend
- latency is high but still acceptable for research-oriented batch experiments
