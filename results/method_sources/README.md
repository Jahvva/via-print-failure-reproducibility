# Historical method sources (inspection only)

These seven Python files are byte-preserved copies of the research workspace's original scripts. Their hashes and original relative paths are recorded in the release preparation verification. They are provided to expose exact algorithm and statistical definitions, not as portable execution commands.

| Source | Role |
|---|---|
| `run_aes_data_scale.py` | Original pool-size protocol, selection, graph/baseline fitting and evaluation |
| `run_via_coverage_diversity_20261103.py` | FIT descriptors, deterministic C1/C2 selection, E-S/E-L construction and fitting |
| `summarize_via_coverage_diversity_20261103.py` | Deterministic-control summaries and conditional contrasts |
| `run_via_selection_repeats_20261103.py` | Randomized subset policies and 18-fit protocol |
| `analyze_via_selection_repeats_20261103.py` | Per-model metrics, evaluation-group and crossed resampling |
| `diagnose_via_selection_modes_20261103.py` | Post-sealing FIT support/mode diagnostics |
| `audit_via_exposure_lr_20261103.py` | Original scheduler and cumulative per-window coefficient accounting |

Some scripts train models, generate labels, read external working directories, or write analysis outputs at their original paths. They were **not executed** during release preparation. For package-local results/figure checks use the root-level documented wrappers; for fixed-model inference use `predict.py`.
