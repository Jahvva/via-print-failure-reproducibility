# Model card — retained final models

## Purpose and limits

The released models rank native via-layout windows by nominal supplied-mask print-failure risk from target geometry alone across the AES and GCD development cohorts. They are not foundry-calibrated manufacturing acceptance models or evidence of unseen-chip generalization. Choose an explicit `--model-id`; no seed is cherry-picked or ensembled.

## Inventory (89 serialized models)

| Family | Configurations | Serialized models |
|---|---|---:|
| Original pool-size comparison (`G3_W0_N4_REG_CE`) | SMALL/LARGE × three seeds | 6 |
| Deterministic geometric selection (`G3_W0_N4_REG_CE`) | C1 compact/C2 diverse × three seeds | 6 |
| Presentation matching (`G3_W0_N4_REG_CE`) | E-S/E-L × three seeds | 6 |
| Randomized selection repetitions (`G3_W0_N4_REG_CE`) | Two policies × three subsets × three shared seeds | 18 |
| Alternative dedicated binary endpoints (`G3_W0_N4_REG_CE`) | 14/16 nm × SMALL/LARGE × three seeds | 12 |
| Deterministic tabular logistic baselines (`GEOM_LR`) | GEOM-SMALL / GEOM-LARGE | 2 |
| Peer neural baselines (`POLYHSD_CE/BS`, `GCN`, `GATV2`, `RGCN`, `LAYOUT_CNN`) | Six families (`BEST` inner-selected step) × three seeds | 18 |
| Stepwise component ablations (`ABL_12D_PROJ`, `ABL_G3_GLOBAL`) | Two ablations (`BEST` inner-selected step) × three seeds | 6 |
| Physics-Decomposed Hazard GNN (`PD_GNN_2REL`, `PD_GNN_3REL`) | Canonical 2-rel SMALL (`BEST`), 2-rel LARGE (`BEST` & `S600`), 3-rel LARGE (`BEST`), 3-rel Tail (`BEST`) × three seeds | 15 |
| **Total** | All retained final models in `model_manifest.csv` | **89** |

Boosted-tree tabular predictions (`GEOM-GBDT`, three seeds) and terminal `S600` peer/ablation metrics are additionally archived in `results/source_data/external_baselines/`. `model_manifest.csv` supplies exact paths, SHA-256 digests, seeds, update counts, and locked AES-calibration thresholds.

## Architectures and inputs

1. **Binary G3/W0/N4 (`G3_W0_N4_REG_CE`, 220,098 params):** Four-layer relation-aware attention encoder on 12-D directional-proximity node inputs and 3-D W0 edges, 192-D global max+mean+N4 readout, `192 -> 64 -> 2` head.
2. **Peer GNNs, CNN, and Ablations:**
   - `POLYHSD_CE` / `POLYHSD_BS` (215,234 params): 4-D polygon coordinates, 142-nm orthogonal-projection edges (`active_proj_4d_e1_graphs.npz`), 128-D global max+mean readout.
   - `ABL_12D_PROJ` (216,002 params): adds 8-directional proximity node attributes on 142-nm projection graphs (`active_proj_12d_w0_graphs.npz`).
   - `ABL_G3_GLOBAL` (216,002 params): adds G3 cardinal nearest-neighbour completion on 128-D global readout (isolating N4).
   - `GCN` (27,266 params), `GATV2` (41,090 params), `RGCN` (53,378 params): four-layer canonical message-passing backbones on G3/W0 graphs with matched 192-D global+N4 readout.
   - `LAYOUT_CNN` (120,226 params): native `2048x2048` binary raster -> lossless `16x16` space-to-depth (`256x128x128`) -> four depthwise-separable residual stages -> pyramid+top-4 readout.
3. **Physics-Decomposed Cumulative Hazard GNN (`PD_GNN_2REL`, 216,522 params; `PD_GNN_3REL`, 313,226 params):** Decouples topological failure logit `z_topo` from monotonic conditional exceedance logits `z_edge(tau_k)` across `tau in {13..20} nm` via cumulative softplus decrements plus auxiliary boundary-distance head `d_hat_nm = 11.0 + softplus(...)`. Scores any tolerance without retraining via exact additive hazard `H(G; tau) = softplus(z_topo) + softplus(z_edge(tau))`.

## Evidence interpretation and release status

Retain all three shared model seeds (`20261003`, `20261004`, `20261005`) when computing group means or conditional intervals. Version `1.1.0` preserves all 50 `v1.0.0-rc3` checkpoints byte-for-byte while adding the 39 peer-baseline, ablation, and `PD-GNN` checkpoints under the same MIT (code) and CC BY 4.0 (contributor-owned weights/tables, subject to `LICENSE-DATA.md` and `licenses/PERMISSION_EVIDENCE.md`) terms.
