# Nominal via print-failure screening: results and inference package

Result tables, retained model weights and deterministic inference entry points for **Physics-Decomposed Geometry-Aware Graph Learning for Tolerance-Agile Nominal Via Print-Failure Screening**. This repository supports inspection and reproduction of all archived tables, quantitative figures, and terminal-checkpoint inference across the 50 original binary/tabular baselines and the 39 peer-baseline, stepwise-ablation, and Physics-Decomposed Monotone Exceedance GNN (`PD-GNN`) models. Both AES and GCD contributed to project development; no independent-chip or wafer-metrology validation is claimed.

Version **1.1.1** aligns documentation, source-data exports, and figure annotations with the exact training implementation (`v1.1.0` added the 39 peer-baseline, stepwise-ablation, and multi-tolerance `PD-GNN` checkpoints across `13–20 nm`), while preserving all 50 original checkpoints, all 88 historical `results/source_data/` files, and all historical workload checks unchanged.

## Repository status

| Item | State |
|---|---|
| Original code (`*.py`, original `runtime/` contributions) | MIT, see `LICENSE`; copied code retains upstream notices |
| Contributors' rights in derived artifacts, results and weights | CC BY 4.0, within the scope of `LICENSE-DATA.md`; this does not grant third-party rights |
| Third-party components | Upstream licences kept, see `licenses/` and `licenses/LICENSE_STATUS.md` |
| LithoBench research use | Explicitly supported by the official supplement, Section F |
| Downloaded data / derived-layout redistribution and relicensing | An explicit upstream grant was not located; this remains an evidence gap, see `licenses/PERMISSION_EVIDENCE.md` |
| Raw benchmark image archive (~14.7 GB) | Not redistributed; provenance documented |
| Records with workstation paths | One `scheduler_source` path sanitized, see `SANITIZATION.md` |
| Citation metadata | Author metadata finalized in `CITATION.cff`; no archive DOI is claimed |

## Contents

| Path | Purpose |
|---|---|
| `model_manifest.csv`, `models/` | All 89 released models (48 original binary GNNs, 2 deterministic logistic baselines, 24 peer/ablation neural fits, and 15 `PD-GNN` exceedance fits); per-file SHA-256 hashes |
| `predict.py`, `runtime/` | Explicit model-ID inference entry point (including `--tolerance-nm` for `PD-GNN`) and deterministic runtime modules |
| `data/` | `graph_cache.npz` (G3/W0), auxiliary projection caches (`active_proj_4d_e1_graphs.npz`, `active_proj_12d_w0_graphs.npz`), sample/cohort metadata, archived predictions, and threshold records |
| `results/source_data/` | All 88 original source-data files (unchanged) plus `external_baselines/` and `physics_decomposed/` |
| `results/analysis/` | Unchanged baseline workload analysis source and archived outputs |
| `figures/` | Plotting script (`plot_figures.py`), schematic/TikZ sources, and PDF/SVG exports |
| `FIGURE_TABLE_MAP.md` | Main and Supplementary figure/table to evidence-file map |
| `DATA_CARD.md`, `MODEL_CARD.md` | Scope, inputs, model families, label rules, and limitations |
| `licenses/` | Upstream notices, verified research-use evidence, and permission boundary |

Run `python verify_manifest.py` before generating new outputs to verify every packaged file's byte size and SHA-256 hash against `MANIFEST.json`.

## Inference

Using the inference environment documented in `runtime/README.md`:

```bash
python predict.py --list-models
python predict.py --model-id SMALL_s20261003 --cohort GCD_development_review --output ../reproduced-inference/small_gcd.csv --device cuda
python predict.py --model-id PD_GNN_2REL_LARGE_BEST_s20261003 --cohort GCD_development_review --tolerance-nm 15 --output ../reproduced-inference/pd_gnn_gcd15.csv --device cuda
```

For binary classifiers, `margin64` is the float64 difference of the two float32 logits. For `PD-GNN` models, `margin64` stores the exact negative log-pass risk score `H(G; tau) = -log P_hat_pass(G; tau) = softplus(z_topo) + softplus(z_edge(tau))` (which decreases monotonically as tolerance `tau` relaxes) at `--tolerance-nm` (`13..20`, default `15`), while `logit0_float32` and `logit1_float32` record auxiliary `z_topo` and clamped contour-distance `d_hat_nm` predictions (supervised against `clip(d_inf, 11, 25)` nm).

## Reproduce quantitative figures

In a Python 3.11 environment with `requirements-figures.txt`:

```bash
python -m pip install -r requirements-figures.txt
python reproduce_figures.py --output ../reproduced-figures
```

This redraws all eight quantitative manuscript and Supplementary figures (`Figures 3–8` and `Figures S1–S2`) directly from `results/source_data/` and verifies canvas bounds, minimum font size (`>= 8.5 pt`), vector text retention, and 600-dpi LZW TIFF resolution.

## Verify descriptive screening workload

```bash
python verify_workload.py --output ../reproduced-workload
```

Reconstructs the original archived confusion counts and Table 5 summary rows using standard library Python only.
