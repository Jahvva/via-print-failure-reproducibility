# Data card — versioned public repository

## Scope and origin

The study uses native via target geometry and nominal labels/physical boundary metrics derived offline from supplied-mask optical simulation. Prediction inputs contain only target-layout geometry; masks, resist images, simulated prints, optical diagnostics, and labels are never predictor inputs. At tolerance `tau`, passing requires one-to-one eight-connected target–print correspondence and symmetric Chebyshev boundary distance `d_inf <= tau` (`15 nm` nominal reference, with multi-tolerance evaluation across `13–20 nm`). None of these simulation tolerances is a foundry-qualified wafer acceptance limit.

Source: LithoBench AES/GCD via assets (`https://github.com/shelljane/lithobench`, commit `9c74e82218e377eaf6d02d113fc1ce6e36c92aa6`; local raw archive 14,696,141,190 bytes, SHA-256 `ec5286d996612b846e102b943ab7d3130c3f17f2e6092f0cc6e3dc87ed3e2a4b`). Retained OpenILT simulator commit: `dabb97c6ca3dfd159362e48273c436444c77353b`. Raw LithoBench image archives are not redistributed here.

## Cohorts and roles

| Cohort | Windows | Role |
|---|---:|---|
| FIT / LARGE | 2,541 | Principal AES training pool |
| SMALL | 822 | Hash-fixed subset of FIT (not additional data) |
| AES calibration | 823 | Calibration gate and locked-threshold construction |
| AES spatial review | 922 | Spatial-component development review |
| GCD development review | 363 | Cross-cohort development review |

## Package records

- `data/graph_cache.npz`, `data/samples.jsonl`, `data/cohorts.json`: primary 12-D G3/W0 portable graph cache and sample/cohort manifests for all 4,649 active windows.
- `data/active_proj_4d_e1_graphs.npz`, `data/active_proj_12d_w0_graphs.npz`, `data/auxiliary_graph_caches.json`: 142-nm orthogonal-projection graph caches for `PolyHSD-CE/BS` (4-D nodes, 1-D edge) and `Abl-12D` (12-D nodes, 3-D W0 edge) across the same 4,649 windows.
- `data/predictions/`: per-model serialized predictions and locked thresholds across all released models.
- `results/source_data/`: all 88 historical CSV/JSON source files (`original/`, `controls/`, `repeats/`, `endpoint_robustness/`, `label_validity/`, `exposure_lr/`) preserved byte-for-byte, plus `external_baselines/` (peer paradigms, ablations, peak allocated training MiB & batch-64 timing, cross-paradigm workload) and `physics_decomposed/` (`PD-GNN` 15-nm, multi-tolerance `14–17 nm` with unified canonical cohort RNG streams, monotonicity audit, and clamped contour-distance diagnostics).
- `results/analysis/`: archived screening-workload script and outputs verified by `verify_workload.py`.

## Access and rights status

Public repository: https://github.com/Jahvva/via-print-failure-reproducibility (version `1.1.1`, author metadata finalized in `CITATION.cff`). Original software is MIT-licensed; contributor rights in non-code derived tables and checkpoints are CC BY 4.0 within the scope of `LICENSE-DATA.md`. Upstream LithoBench research use is documented in `licenses/PERMISSION_EVIDENCE.md`, and the single workstation path sanitization in `results/source_data/exposure_lr/audit.json` is recorded in `SANITIZATION.md`.
