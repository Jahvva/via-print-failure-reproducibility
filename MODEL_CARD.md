# Model card — retained final models

## Purpose and limits

The models rank native via-layout windows by nominal supplied-mask print-failure risk from geometry alone. They support the manuscript's development-cohort comparisons. They are not validated manufacturing acceptance models or evidence of independent-design generalization. Use the explicit model ID; this package has no preferred seed, ensemble, or replacement of the historical working repository's `LAST` setting.

## Inventory

| Family | Configurations | Final graph models |
|---|---|---:|
| Original pool-size comparison | SMALL/LARGE × three seeds | 6 |
| Deterministic geometric selection | C1 compact/C2 diverse × three seeds | 6 |
| Presentation matching | E-S/E-L × three seeds | 6 |
| Randomized selection repetitions | Two policies × three subsets × three shared seeds | 18 |
| Alternative endpoints | 14/16 nm × SMALL/LARGE × three seeds | 12 |
| **Total** | All retained final graph fits | **48** |

Two separately solved geometric logistic-regression baselines, GEOM-SMALL and GEOM-LARGE, bring the serialized model inventory to 50 files. The six inner checkpoint-selection runs are not additional final graph models. Original 15-nm models are not duplicated as newly trained endpoint-sensitivity fits. `model_manifest.csv` supplies exact paths, hashes, identities, seeds, endpoint, update budget, and archived calibration thresholds.

## Architecture and inputs

Building on Wang et al.'s relation-aware architecture, the graph model uses four message-passing layers, width 64, one attention head, and 220,098 trainable parameters. Native rectangles become nodes with four normalized geometric attributes plus eight directional proximity descriptors. G3 controls connectivity independently of those node features; W0 edge inputs are normalized distance plus two zero channels. The runtime preserves the implemented transformed-node residual, relation-wise aggregation, normalization, and edge propagation; it does not claim literal identity to every equation in the reference paper.

The readout concatenates global max, global mean, and channel-wise top-four mean vectors. The top-four choice is independent per channel with `k=min(4,n)`, not a common selection of four nodes. A 192→64→2 head produces logits. All parameters were trained from scratch; this release contains their fixed terminal values.

GEOM uses the archived geometry-summary transforms and logistic coefficients. It was not trained using the graph model's 600-update Adam protocol. Its transforms are fitted on the corresponding training partition.

## Fitting provenance

The principal comparisons and randomized repeats use 600 optimizer updates per fit. E-S/E-L instead use 598/1,905 updates to match within-class presentations; their equally weighted class-specific CE differs from ordinary batch-mean CE. Matching presentations does not establish equal compute, optimizer-state trajectories, or a pure causal exposure effect. Do not aggregate these budgets under a generic identical-training claim.

The three shared model seeds are 20261003, 20261004, and 20261005. Subset-selection RNG streams and model seeds are distinct. The 18 randomized models cross six subsets with three shared seeds; overlapping subsets and shared seeds do not make 18 independent designs.

## Outputs and verification

`predict.py --list-models` enumerates available identities. Graph-model ranking scores are computed as float64 differences of the two float32 logits to avoid additional ties from softmax saturation. Locked review flags compare score against the model's archived AES-calibrated threshold using `>=`. The target recall used in calibration is not a guarantee of achieved GCD recall.

Use only trusted checkpoint files from the verified release: PyTorch archives are serialized model artifacts. The inference entry point uses the included runtime dependency chain rather than the earlier frozen-model policy. Inference checks and their numerical tolerances are reported in the release verification records; platform changes may affect floating-point agreement. This card does not assert universal bitwise reproducibility.

`runtime/inference_verification.json` records the completed preparation replay:
all 50 models across three cohorts reproduced 105,400 archived scores exactly on
the tested CUDA environment. Seven actual CPU CLI checks covered GEOM, original
pool size, deterministic selection, presentation matching, randomized selection,
and both alternative endpoints. Their maximum absolute score difference was
below 8.65e-6, with no GCD locked-threshold flag changes. CPU checks did not cover
every model/cohort combination. A clean dependency installation was not tested.

## Evidence interpretation and release status

Keep all models when reproducing means or intervals. Do not select seeds using review metrics. Conditional bootstrap intervals fix fitted models; exploratory crossed intervals resample subset and shared seed indices without refitting. Neither interval includes independent-design/process variation. Coverage gains do not establish a consistent C2 predictive advantage, and high recall curve performance does not establish low locked-threshold workload.

No models were trained or selected for release packaging. The repository is public; version 1.0.0-rc3 updates metadata without changing the 50 model files retained in v1.0.0-rc1. The publisher has selected CC BY 4.0 for its rights in trained weights, as scoped in `LICENSE-DATA.md`. This declaration does not grant third-party rights or establish the unresolved redistribution scope of upstream-derived layout data. See `licenses/PERMISSION_EVIDENCE.md`. Creator metadata now name the five authors of the accompanying article; no archive DOI is claimed.
