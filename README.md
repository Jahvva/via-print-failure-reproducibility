# Nominal via print-failure prediction: results and inference package

Result tables, retained model weights and inference entry points for **Geometry-Aware Graph Learning for Nominal Via Print-Failure Prediction: A Controlled Empirical Study**. This repository supports inspection and reproduction of the archived results and of inference with the released models. It is not a turnkey training release, and it is not a claim of independent-design validation or manufacturing validation: both AES and GCD contributed to project development. No model was trained, selected, or ensembled to create this repository.

This package supports inspection and reproduction of archived results and inference with the retained models. It is not a turnkey training release or a claim of independent-design validation. Both AES and GCD contributed to project development. No model was trained, selected, or ensembled to create this package.

## Repository status

| Item | State |
|---|---|
| Code (`*.py`, `runtime/`) | MIT, see `LICENSE` |
| Derived data, results, weights (`data/`, `results/`, `models/`, `figures/`) | CC BY 4.0, see `LICENSE-DATA.md` |
| Third-party components | Upstream licences kept, see `licenses/` and `licenses/LICENSE_STATUS.md` |
| Raw benchmark image archive (~14.7 GB) | Not redistributed; provenance documented |
| Records with workstation paths | One `scheduler_source` path sanitized, see `SANITIZATION.md` |
| Citation metadata | `CITATION.cff` reserved; author list and article DOI are inserted at publication |

The scope limitations below travel with the files: the labels are simulated outcomes of a supplied mask and nominal optical model, the released thresholds are AES-calibrated, and the conditional intervals describe the archived computation rather than a production process.

## Contents

| Path | Purpose |
|---|---|
| `model_manifest.csv`, `models/` | All 48 final graph models and two deterministic geometric baselines; per-file identity and hashes |
| `predict.py`, `runtime/` | Explicit model-ID inference entry point and the retained implementation dependency chain |
| `data/` | Graph inputs, sample/cohort metadata, archived predictions, threshold records, and provenance |
| `results/source_data/` | Unchanged 88-file manuscript source-data snapshot, including archived intervals, subset records, and endpoint predictions |
| `results/analysis/` | Unchanged workload analysis source and its archived outputs |
| `figures/` | Unchanged plotting source, schematic source, and the current PDF/SVG exports |
| `FIGURE_TABLE_MAP.md` | Current main/Supplementary figure and table to evidence-file map |
| `DATA_CARD.md`, `MODEL_CARD.md` | Scope, inputs, model groups, label rules, and limitations |
| `licenses/` | Upstream notices and unresolved original-material licensing status |
| `CITATION.cff` | Citation metadata; the author list and article DOI are inserted at publication |
| `verification/` | Preparation checks for quantitative figures and screening-workload reproduction |

The old working repository's `LAST` policy is not used. Choose a model ID explicitly; the package does not choose a preferred seed or combine model predictions.

After unpacking the frozen archive, run `python verify_manifest.py` to check all packaged files against `MANIFEST.json`. Additional outputs written under `reproduced/` are not part of the frozen input manifest.

## Inference

Use the inference environment documented in `runtime/README.md`; it is separate from the modern figure environment below. Then, from this directory:

```bash
python predict.py --list-models
python predict.py --model-id SMALL_s20261003 --cohort GCD_development_review --output ../reproduced-inference/small_gcd.csv --device cpu
```

The score is the float64 difference of two float32 graph logits, not a softmax probability. Locked operating-point flags use the archived AES-calibration thresholds and `score >= threshold`; GCD labels do not recalibrate those thresholds. See the model manifest and `MODEL_CARD.md` for endpoint/model identities. Consult the packaged inference verification report before interpreting numerical agreement across a different platform.

Preparation replay covered all 50 models on all three archived cohorts (105,400 scores): CUDA scores matched the archives exactly in the measured environment. Seven representative models also passed the actual CPU CLI on GCD, with maximum absolute score difference 8.65e-6 and no locked-threshold flag differences. The CPU result is a tolerance check, not a bitwise claim. See `runtime/inference_verification.json`; fresh-environment installation remains untested.

## Reproduce current quantitative figures

In a separate Python 3.11 environment:

```bash
python -m pip install -r requirements-figures.txt
python reproduce_figures.py --output reproduced/figures
```

The output directory must be empty or new. The wrapper only redirects paths in the unchanged plotting module. It redraws Figures 3–6 and Supplementary Figures S1–S2 from archived tables and curves, without fitting models, changing scores, or generating new bootstrap draws. It exports PDF/SVG plus PNG and 600-dpi TIFF previews. Its built-in checks verify canvas bounds, minimum text size, vector text, and raster resolution. All six regenerated PNGs matched the current manuscript figures pixel for pixel in the preparation environment (Python 3.11.15, packages pinned in `requirements-figures.txt`, Arial installed). Font substitution on other systems can change layout; it does not change data. Captions remain in the manuscript.

Figure 1 is a schematic, not an observed graph. Its unchanged editable source is `figures/geometry_to_graph.py`; its PDF/SVG are under `figures/published/`. Figure 2 is a LaTeX/TikZ workflow; `figures/workflow_source.tex` preserves the figure environment. It is built as part of the separate manuscript submission source, not by the quantitative plotting command.

## Verify descriptive screening workload

This check requires only Python's standard library:

```bash
python verify_workload.py --output reproduced/workload
```

The unchanged archived analysis reads fixed predictions and calibration thresholds, reconstructs confusion counts, and compares new outputs with the archived tables. It does not recalibrate, resample, retrain, or modify inputs. Preparation checks reproduced all 36 per-model rows, 12 summary rows, and six original GCD operating-point checks. The Table 3 summaries use only the 15-nm rows. The comparison reports both byte identity and content identity because newline conventions can differ across operating systems.

## Reproduction boundary

The archived conditional intervals, bootstrap distributions, and detailed methodological records are included. This release does not promise that every historical research script runs standalone: some source-data scripts retain paths to the original research workspace or include training/label-generation operations. Use the explicit entry points above; do not execute archived scripts indiscriminately. Full end-to-end ILT simulation, raw-image reconstruction, original training execution, and new bootstrap replication are outside the tested package scope.

Raw LithoBench target/mask/resist images are not duplicated here. Their source pointer, archive hash, and the distinction between upstream code licenses and raw-data redistribution rights are recorded in `DATA_CARD.md`. The upstream raw archive was approximately 14.7 GB. Derived target geometry may also carry upstream restrictions; its presence in this local candidate does not establish a redistribution license.

Historical metadata files under `results/source_data/original/` are evidence, not current repository metadata. In particular, `dataset_metadata_draft.json` is not a registered record; the unused LithoSim entry in `dataset_citations_draft.bib` is not a dataset used for this study. One scheduler-source record retains a local username path; review it before publication rather than silently altering archived evidence.

## Interpretation

Ranking-curve FPR98 and fixed AES-calibrated workload use different threshold procedures. Conditional intervals fix archived models and specified evaluation groups; exploratory crossed intervals additionally resample subset and shared model-seed indices without refitting. Neither establishes independent-design or manufacturing-level generalization. Descriptor coverage is not proof of predictive improvement or complete physical failure-mechanism coverage.
