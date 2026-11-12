# Public-release checklist

This is a local, reviewable release candidate. No upload, DOI registration, licensing decision, or author approval is implied by the presence of these files.

## Prepared and checked

- [x] Current source-data and workload records copied without changing original files.
- [x] All six quantitative figures regenerated from the unchanged plotting script and archived data; regenerated PNG pixels match the current manuscript figures.
- [x] Workload check reproduces 36 per-model rows and 12 summaries; all six original GCD locked operating points agree.
- [x] Graph models, geometric baselines, input geometry, thresholds, and provenance organized separately from the manuscript submission files.
- [x] Current figure/table evidence map, data card, and model card prepared.
- [x] Archived procedural sources distinguished from tested portable entry points.
- [x] Raw 14.7-GB benchmark image archive excluded; upstream source/hash documented.
- [x] No training, checkpoint replacement, ensembling, seed selection, or new experimental/bootstrap result introduced.

Inference verification is a separate acceptance item: consult the inference report generated alongside the package. Do not infer that it passed merely from the inventory being complete. The final packaging report also records complete file hashes and source-integrity checks.

## Required before public upload

- [ ] Author/creator names, affiliations, ORCIDs and order approved. These may be filled last, but must precede public repository metadata.
- [ ] Author confirms the right to distribute original code, derived geometry/labels, predictions and model weights; upstream raw-data/code licenses reviewed separately.
- [x] Explicit licenses chosen for original code (MIT, `LICENSE`) and data/model artifacts (CC BY 4.0, `LICENSE-DATA.md`). Author confirmation of the right to distribute remains outstanding.
- [x] Historical local-path disclosure resolved: the `scheduler_source` path is sanitized in this tree and the original and published SHA-256 values are recorded in `SANITIZATION.md`.
- [ ] Metadata scan of copied provenance records completed before upload, including stale relative paths and historical draft citation files.
- [ ] Inference QA result and its tolerances reviewed; limitations stated if any models were not verified on the release runtime.
- [ ] Funding, conflicts, data redistribution permissions, and final AI-use statement approved in the manuscript. Do not infer “none” from a blank field.
- [ ] Replace the reserved `CITATION.cff` author entries (`family-names: TBD`) with the approved creator list. A placeholder file is deliberately kept rather than an invented author list.
- [ ] Choose the final release version and public repository identity; freeze files and retain the final manifest.
- [ ] Reserve the Zenodo DOI when creating the deposit; insert the real identifier into metadata and manuscript. Do not invent or pre-claim a registered DOI.
- [ ] Obtain explicit author authorization before public upload/publish. The clean repository and Zenodo archive must refer to the same frozen version.
- [ ] Recheck manuscript links and Data Availability wording after actual publication of the release.

## Excluded intentionally

Reference-paper PDFs, personal workspace caches, old submission ZIPs, training recovery checkpoints, the historical default `LAST` model policy, and raw target/mask/resist image archives are not required for this results-and-inference release. The journal's LaTeX template/manuscript source is delivered separately for submission; it is not bundled into this clean code/data package.
