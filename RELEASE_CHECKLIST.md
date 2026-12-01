# Public repository and metadata checklist

The repository is public at `https://github.com/Jahvva/via-print-failure-reproducibility`.
Version **1.1.1** aligns method documentation, GPU resource definitions, and unified RNG contrast tables with the exact implementation on top of `v1.1.0` (peer-paradigm baselines, stepwise graph component ablations, and multi-tolerance Physics-Decomposed Monotone Exceedance GNN `PD-GNN` checkpoints), while preserving the `v1.0.0-rc1` scientific baseline and `v1.0.0-rc2`/`v1.0.0-rc3`/`v1.1.0` tags unchanged. No archive DOI is claimed.

## Completed or documented

- [x] Public repository URL recorded; `v1.0.0-rc1`, `v1.0.0-rc2`, `v1.0.0-rc3`, and `v1.1.0` tags retained untouched.
- [x] Version `1.1.1` consistent across `CITATION.cff`, `README.md`, `MODEL_CARD.md`, `DATA_CARD.md`, `FIGURE_TABLE_MAP.md`, and `MANIFEST.json`.
- [x] Original-software MIT and contributor-owned artifact CC BY 4.0 declarations recorded with third-party exclusions; upstream notices retained.
- [x] Official LithoBench research-use statement documented in `licenses/PERMISSION_EVIDENCE.md`.
- [x] Owner reported no additional authorization record; upstream-derived redistribution scope explicitly left unconfirmed.
- [x] All 48 original binary GNN models, two GEOM logistic baselines, and all 88 original `results/source_data/` files retained byte-for-byte without modification.
- [x] Added 39 peer-baseline (`POLYHSD_CE`, `POLYHSD_BS`, `GCN`, `GATV2`, `RGCN`, `LAYOUT_CNN`), stepwise-ablation (`ABL_12D_PROJ`, `ABL_G3_GLOBAL`), and `PD-GNN` (`PD_GNN_2REL`, `PD_GNN_3REL`) checkpoints (89 total models in `model_manifest.csv`), auxiliary projection graph caches, and `external_baselines/` + `physics_decomposed/` source tables.
- [x] Preparation QA rerun and passed for `v1.1.1`: `verify_manifest.py` (593 files, 0 failures), `verify_workload.py` (`PASS`), `reproduce_figures.py` (all 8 quantitative figures pass PDF/SVG/PNG/600-dpi TIFF QA), and `predict.py` CUDA inference across original, peer, CNN, ablation, and multi-tolerance `PD-GNN` families.
- [x] Raw 14.7-GB benchmark image archive excluded; source and local checksum documented.
- [x] Existing scheduler-path sanitization described consistently in `SANITIZATION.md`.
- [x] Creators finalized in `AUTHORS.md` and `CITATION.cff` (five authors and first-author ORCID `0009-0009-3196-9678`).
- [x] Regenerated `MANIFEST.json`, verified snapshot integrity, and synchronized manuscript version reference (`v1.1.1`).

## Still open

- [ ] Designate the corresponding author in `AUTHORS.md` and `\corres{}` in `Paper/Paper.tex` prior to journal submission.
- [ ] Obtain or locate upstream terms/clarification covering redistribution and relicensing of the downloaded data and derived layout geometry (`licenses/PERMISSION_EVIDENCE.md`).
- [ ] Test a fresh clean-machine dependency installation.

## Intentionally excluded

Reference-paper PDFs, workspace caches, old submission ZIPs, intermediate training checkpoints, the historical `LAST` policy, and raw target/mask/resist image archives remain outside this results-and-inference package.
