# Public repository and metadata checklist

The repository is already public. Version 1.0.0-rc3 adds author/ORCID metadata
to the unchanged v1.0.0-rc1 scientific payload and the v1.0.0-rc2 permission evidence.
Publication, citation completeness and upstream-data permissions are tracked
separately below. No archive DOI is claimed.

## Completed or documented

- [x] Public repository URL recorded; v1.0.0-rc1 scientific baseline identified.
- [x] Version consistent across CFF, README, cards and manifest for this revision.
- [x] Original-software MIT and contributor-owned artifact CC BY 4.0 declarations recorded with third-party exclusions; upstream notices retained.
- [x] Official LithoBench research-use statement documented in `licenses/PERMISSION_EVIDENCE.md`.
- [x] Owner reported no additional authorization record; upstream-derived redistribution scope explicitly left unconfirmed.
- [x] All 48 final GNN models, two GEOM baselines, inputs, predictions, thresholds and numerical results retained without modification.
- [x] Existing preparation QA retained: six quantitative figures, workload checks, all-model CUDA replay and representative CPU checks. These tests were not rerun by this metadata revision.
- [x] Supported portable entry points distinguished from historical procedural sources.
- [x] Raw 14.7-GB benchmark image archive excluded; source and local checksum documented.
- [x] Existing scheduler-path sanitization described consistently; `SANITIZATION.md` is provenance, not an anonymity claim.
- [x] Historical draft deposition metadata identified as provenance, not current citations.
- [x] Manifest scope includes publication metadata and licence files; excludes itself and local VCS/cache/output files.
- [x] Funding, conflicts and AI-use declarations completed in the manuscript; they do not resolve upstream-data permissions.

## Still open

- [x] Replace TBD creators in `AUTHORS.md` and `CITATION.cff`, and finalize copyright-holder names when approved. Done in `77965f5` (five authors, copyright holder, `MODEL_CARD` note) and `9cde719` (first-author ORCID 0009-0009-3196-9678); the corresponding author is still to be designated. Do not ingest placeholders as final citation metadata.
- [ ] Obtain or locate upstream terms/clarification covering redistribution and relicensing of the downloaded data and derived layout geometry. Research use is supported; the further scope remains unconfirmed.
- [ ] Test a clean dependency installation. Existing replay success does not establish fresh-install portability.
- [ ] After any further changes, regenerate the manifest, verify the exact publication snapshot and synchronize the manuscript's cited version. Do not move the original v1.0.0-rc1 tag.

A GitHub Release page and a DOI-backed archive can be added separately. Neither
is implied by a Git tag. Add a DOI only after obtaining a real identifier;
absence of a DOI does not mean the existing repository is not public.

## Intentionally excluded

Reference-paper PDFs, workspace caches, old submission ZIPs, recovery
checkpoints, the historical LAST policy and raw target/mask/resist image
archives are outside this results-and-inference package. The manuscript and
journal template are delivered separately. This metadata task does not retrain
models, select seeds, run inference, resample groups or change scientific claims.
