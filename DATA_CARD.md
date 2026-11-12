# Data card — versioned public repository

## Scope and origin

The study uses native via target geometry and nominal labels derived offline from supplied-mask simulation. Prediction inputs contain only target-layout geometry. Masks, resist images, simulated prints, optical diagnostics, and labels are not predictor inputs. The primary endpoint combines one-to-one target–print correspondence defined by actual overlap with the project-defined 15-nm symmetric boundary-distance rule. It is not a foundry-qualified manufacturing acceptance limit. Alternative 14/16-nm endpoint results are separately identified and do not replace the primary labels.

Source: LithoBench AES/GCD via assets, recorded from `https://github.com/shelljane/lithobench`, source commit `9c74e82218e377eaf6d02d113fc1ce6e36c92aa6`. The recorded download points to Google Drive ID `1MzYiRRxi8Eu2L6WHCfZ1DtRnjVNOl4vu` (availability is not guaranteed by this package). Local raw archive size: 14,696,141,190 bytes; locally recorded SHA-256: `ec5286d996612b846e102b943ab7d3130c3f17f2e6092f0cc6e3dc87ed3e2a4b`. This is an integrity identifier for the studied archive, not a publisher-issued persistent dataset identifier.

The retained OpenILT source commit is `dabb97c6ca3dfd159362e48273c436444c77353b`. Its code license does not establish the redistribution rights of the separately downloaded raw benchmark assets. The raw image archive is excluded from this package; obtain it from the upstream source subject to its applicable terms. Do not use the unrelated OpenHSDBench or reserved LithoSim records as provenance for these experiments.

## Cohorts and roles

| Cohort | Windows | Role |
|---|---:|---|
| FIT / LARGE | 2,541 | Training pool |
| SMALL | 822 | Hash-fixed subset of FIT, not additional data |
| AES calibration | 823 | Calibration/gate and locked-threshold construction |
| AES spatial review | 922 | Development review |
| GCD development review | 363 | Cross-cohort development review |

The full accepted AES release has 7,384 windows. Buffer examples are outside the principal comparison. Sample metadata and cohort membership, not this overview, are the authoritative per-ID records. Spatial grouping reduces specified overlap; it does not establish untouched independent designs. GCD source-index blocks are not validated physical regions.

## Package records

- `data/graph_cache.npz`, `data/samples.jsonl`, `data/cohorts.json`: portable inference inputs and metadata; exact provenance is in the copy/model manifests. Graphs use one native rectangle per node, 12 node attributes, G3 connectivity, W0 three-channel edges, and two relation types.
- `data/predictions/`: original per-model archived predictions and threshold/summary records. Endpoint CSV records are also under `data/endpoint/`.
- `results/source_data/sample_groups.csv` and `cohorts.json`: statistical grouping and cohort records used in manuscript analyses.
- `results/source_data/original/`: original pool-size metrics, curve coordinates, paired conditional intervals, locked operating points, and archived post hoc distributions.
- `results/source_data/controls/`: deterministic C1/C2 selection and presentation-matched controls.
- `results/source_data/repeats/`: six randomized subsets, three shared model seeds, 18 fixed fits, coverage/mode diagnostics, conditional and exploratory contrasts.
- `results/source_data/endpoint_robustness/`: 14/15/16-nm labels, prediction rows, calibrated thresholds, metrics, and archived comparisons. The 15-nm predictions reuse original models.
- `results/source_data/label_validity/`: count-only tolerance, topology, and overlap-support audits. These are not new performance estimates.
- `results/source_data/exposure_lr/`: original scheduler and nominal-loss-coefficient audit records.
- `results/analysis/`: raw confusion counts and derived screening workload, including the 15-nm Table 3 summaries.

CSV headers and JSON keys retain the archived schema. `failure=1`/`passing=0` label semantics apply to the prediction records. Model/arm names and sample IDs must be joined explicitly; row position is not a safe cross-file key. Preserve cohort and endpoint columns when combining data.

## Leakage and uncertainty boundaries

C1/C2 use FIT labels for fixed class quotas and class-specific candidate pools; label-independent geometric summaries determine within-class selection. Transformations and radii are FIT-only. Validation labels/model scores do not choose subsets. Deterministic and randomized policies are distinct controls, not identical algorithms rerun with new model seeds.

Full-FIT coverage includes selected windows' zero-distance self-matches. Unselected-FIT coverage removes them. The repeated coverage audit is label-blind, whereas main Figure 5(a)'s deterministic selection audit is within-class. Supported mode–motif combinations have at least ten FIT examples; missing means zero selected and thin means fewer than five, so missing is included in thin. These definitions describe observed support, not exhaustive physical mechanisms.

Models and archived results are fixed. The package does not add training seeds, relabel raw assets, update thresholds, or estimate deployment cost. See the manuscript/Supplementary Methods for the exact resampling units, estimands, and prior-exposure qualifications.

## Access and rights status

The repository is public at https://github.com/Jahvva/via-print-failure-reproducibility. This 1.0.0-rc2 metadata revision preserves the v1.0.0-rc1 scientific payload. No archive DOI is claimed; creator metadata remain pending. The publisher has selected MIT for original software and CC BY 4.0 for contributors' rights in non-code artifacts, subject to the scope and third-party exclusions in `LICENSE-DATA.md`.

The official LithoBench supplement, Section F, explicitly supports research use. An explicit upstream grant covering redistribution or relicensing of the downloaded archive and derived layout geometry was not located in the reviewed sources. The project owner reported no additional authorization record for this review. This is an unresolved evidence gap, not a finding that upstream prohibits redistribution. Public access and the project's selected licences do not by themselves establish third-party permission. Exact sources and the remaining confirmation route are in `licenses/PERMISSION_EVIDENCE.md`.

The public `results/source_data/exposure_lr/audit.json` contains a documented replacement of the workstation-specific `runtime.scheduler_source` path. Its numerical content is unchanged. `SANITIZATION.md` records both hashes and retains the original path as provenance; this is path portability cleanup, not full anonymization. No further scientific record is modified by this metadata revision.
