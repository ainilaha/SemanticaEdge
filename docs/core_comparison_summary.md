# Core Comparison Summary

## What Was Done

Validated the three target Qwen experiment namespaces for the controlled corpus: full canonicalization, weak canonicalization, and append-only baseline. The current workspace contains valid weak canonical and append-only summaries, but the current `outputs/qwen/runs/canonical_full/summary.json` for full canonicalization is missing. `DASHSCOPE_API_KEY` is not set in this shell, so the missing full canonical run was not rerun. A historical full-canonical summary exists in Git commit `0103af1`, but it is treated only as archival context, not as a current validated output.

## Output Validation

| Condition | Summary path | Exists | Valid current run | Notes |
|---|---:|---:|---:|---|
| full canonical | `outputs/qwen/runs/canonical_full/summary.json` | no | no | missing summary.json |
| weak canonical | `outputs/qwen/runs/canonical_weak/summary.json` | yes | yes | ok |
| append-only | `outputs/qwen/runs/append_only/summary.json` | yes | yes | ok |

Archival full-canonical context: found in git commit 0103af1; excluded from primary current-output comparison.

## Results: Global Comparison

| Condition | Docs | New nodes | Reused nodes | Reuse ratio | New edges | Final nodes | Final edges | API calls | Total latency sec | Mean latency sec/call | Prompt tokens est |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| weak_canonical_current | 64 | 125 | 86 | 0.408 | 114 | 125 | 114 | 128 | 1989.347704 | 15.541779 | 157049 |
| append_only_current | 64 | 212 | 0 | 0.000 | 138 | 212 | 138 | n/a | n/a | n/a | n/a |

Current valid weak-vs-append node savings: `87` fewer final nodes for weak canonical than append-only (`212 - 125`).
Current valid weak-vs-append edge savings: `24` fewer final edges for weak canonical than append-only (`138 - 114`).

## Results: Group-Level Findings

| Condition | Group | Docs | Mean new nodes/doc | Mean reused nodes/doc | Reuse ratio | Mean new edges/doc | Node savings/doc vs append | Edge savings/doc vs append |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| weak_canonical_current | core | 16 | 1.625 | 1.438 | 0.469 | 1.312 | 1.5 | 0.75 |
| weak_canonical_current | paraphrase | 16 | 3.000 | 0.938 | 0.238 | 2.500 | 0.8125 | 0.1875 |
| weak_canonical_current | updates | 16 | 1.562 | 1.562 | 0.500 | 1.688 | 1.5625 | 0.1875 |
| weak_canonical_current | boundary | 16 | 1.625 | 1.438 | 0.469 | 1.625 | 1.5625 | 0.375 |
| append_only_current | core | 16 | 3.125 | 0.000 | 0.000 | 2.062 | 0 | 0 |
| append_only_current | paraphrase | 16 | 3.812 | 0.000 | 0.000 | 2.688 | 0 | 0 |
| append_only_current | updates | 16 | 3.125 | 0.000 | 0.000 | 1.875 | 0 | 0 |
| append_only_current | boundary | 16 | 3.188 | 0.000 | 0.000 | 2.000 | 0 | 0 |

Key current-output observations:
- Append-only has zero reuse by construction and reaches 212 final nodes and 138 final edges.
- Weak canonicalization reuses 86 node instances, reaches 125 final nodes and 114 final canonical edges, and saves 87 nodes versus append-only.
- Paraphrase documents show weaker reuse under weak canonicalization than other groups: reuse ratio 0.238 versus 0.469 for core, 0.500 for updates, and 0.469 for boundary.
- Boundary documents show substantial weak-mode reuse. This may be valid reuse of repeated boundary documents across repeat 2, but it is also the group most in need of manual audit to rule out over-merging.

## Mechanism Check

The full `full > weak > append-only` claim cannot be evaluated from current valid filesystem outputs because the full canonical Qwen summary is missing and the API key is unavailable for rerun. The current valid evidence supports `weak > append-only` for reuse and compactness: weak canonicalization has nonzero reuse, fewer final nodes, and fewer final edges than append-only. The `full > weak` part remains unverified in the current workspace.

Archival context from commit `0103af1` is not used as primary evidence because it is not present as a current output directory and predates some current metadata/profiling changes. If the archival summary is accepted only as context, it does not cleanly establish `full > weak`; its totals are close to weak and must be rerun under the current code before being used in the paper.

## Figures And Tables

No new three-way figures were generated because the current full canonical condition is missing. The existing plotting pipeline can still generate canonical-vs-append-only figures when valid full canonical and append-only summaries are present, but it should not be used to imply a three-way result without a valid current full run.

Generated analysis tables use only current valid filesystem outputs:
- [core_comparison_global_metrics.csv](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/docs/core_comparison_global_metrics.csv)
- [core_comparison_group_metrics.csv](/Users/lahaale/Downloads/AGI_project/SemanticaEdge/docs/core_comparison_group_metrics.csv)

## Uncertainties

- Full canonical current output is missing: `outputs/qwen/runs/canonical_full/summary.json` does not exist.
- `DASHSCOPE_API_KEY` is not set, so the missing full canonical condition could not be rerun.
- Append-only run predates prompt profiling, so API-call and latency metrics are unavailable for that condition.
- Weak run includes prompt profiling and reports 128 API calls, 1989.347704 seconds total latency, and 15.541779 seconds mean latency per call.
- Group D boundary behavior requires manual audit because reuse is high under weak canonicalization.

## Next Steps

1. Export a valid `DASHSCOPE_API_KEY` and rerun full canonical:
   ```bash
   python3 scripts/run_experiment.py --backend qwen --dataset controlled --repeat 2
   ```
2. Rerun or refresh append-only if profiling parity is needed:
   ```bash
   python3 scripts/run_experiment.py --backend qwen --dataset controlled --repeat 2 --merge-mode append_only
   ```
3. Recompute the three-way comparison after full canonical is valid.
4. Extend plotting only after all three summaries are current and valid.
5. Manually audit 20 to 40 merge cases, especially paraphrase and boundary examples.

