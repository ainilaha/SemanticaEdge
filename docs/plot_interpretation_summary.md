# Plot Interpretation Summary

## Summary Validation

| Condition | Path | Status | Notes |
|---|---|---|---|
| full canonical | `outputs/qwen/runs/canonical_full/summary.json` | invalid | missing summary file |
| weak canonical | `outputs/qwen/runs/canonical_weak/summary.json` | valid | 64 document records; nonzero totals |
| append-only | `outputs/qwen/runs/append_only/summary.json` | valid | 64 document records; nonzero totals |

## Plots Generated

No three-way comparison plots were generated. The required full canonical summary `outputs/qwen/runs/canonical_full/summary.json` is missing, so plotting full/weak/append together would be invalid.

Requested plots not generated due to missing full canonical input:
- `three_way_node_growth.pdf`
- `three_way_group_reuse_ratio.pdf`
- `three_way_node_savings_vs_append_only.pdf`
- `three_way_boundary_behavior.pdf`

## Main Visual Findings

No valid three-way visual finding can be made from the current filesystem outputs. The existing valid outputs support a weak-vs-append-only comparison, but the full canonical condition is unavailable in the required location.

## Mechanism Ordering Check

The expected ordering `full > weak > append-only` is not visually testable until the full canonical summary is restored or rerun successfully. Current valid outputs only support checking `weak > append-only`.

## Group B Paraphrase

Cannot assess full-vs-weak separation visually because full canonical is missing. Prior tabular validation showed weak canonicalization has lower paraphrase reuse than other groups, but the requested plot was not generated.

## Group D Boundary

Cannot assess full-vs-weak boundary selectivity visually because full canonical is missing. Boundary behavior should remain a priority for manual audit once full canonical outputs are available.

## Anomalies Or Unclear Results

- `outputs/qwen/runs/canonical_full/summary.json` is missing in the current workspace.
- `DASHSCOPE_API_KEY` is not set in this shell, so the missing full canonical run was not rerun.
- `outputs/qwen/runs/canonical_weak/summary.json` and `outputs/qwen/runs/append_only/summary.json` are valid and nonzero, but they are insufficient for a three-way plot.

## Required Next Command

After setting `DASHSCOPE_API_KEY`, regenerate the missing full canonical condition:
```bash
python3 scripts/run_experiment.py --backend qwen --dataset controlled --repeat 2
```
