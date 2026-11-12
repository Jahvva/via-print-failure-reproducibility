# Current manuscript evidence map

Numbers below refer to the current November 2026 manuscript, not the superseded November 5 submission ZIP. Paths are relative to this package. `D` abbreviates `results/source_data/`. Entries identify source records and the corresponding archived summaries; they do not imply that every old script is a portable entry point.

## Figures

| Figure | Editable source / plotting function | Evidence inputs | Current vector exports |
|---|---|---|---|
| 1 Geometry-to-graph schematic | `figures/geometry_to_graph.py` | Conceptual illustration; no observed sample/data | `figures/published/geometry_to_graph.{pdf,svg}` |
| 2 Predictor/supervision workflow | `figures/workflow_source.tex` (TikZ environment extracted unchanged) | Method definition; no plotted observations | Built in main manuscript; no separate scientific plot |
| 3 Five-panel performance and seed summary | `figures/plot_figures.py::performance_seed_summary` | `D/original/via_20261102/source_metrics.csv`, `source_bootstrap_intervals.csv` | `figures/published/performance_seed_summary.{pdf,svg}` |
| 4 Three-panel conditional contrasts | `::conditional_uncertainty` | `D/original/via_robustness_20261102/paired_differences.csv` | `figures/published/main_uncertainty.{pdf,svg}` |
| 5 Selection-distance and deterministic controls | `::controls` | `D/controls/geometry_selection_audit.json`, `contrasts.csv`, `all_metrics.csv` | `figures/published/coverage_exposure_controls.{pdf,svg}` |
| 6 ROC curves and transferred points | `::threshold_transfer` | `D/original/via_20261102/source_gcd_roc_curves.csv`, `source_locked_operating_points.csv` | `figures/published/threshold_transfer.{pdf,svg}` |
| S1 Coverage and observed modes | `::geometry_modes` | `D/repeats/geometry_coverage.csv`, `FIT_mode_coverage.csv` | `figures/published/geometry_mode_coverage.{pdf,svg}` |
| S2 Eighteen repeated fits | `::repeat_performance` | `D/repeats/all_metrics.csv` | `figures/published/selection_repeat_performance.{pdf,svg}` |

`reproduce_figures.py` executes the six quantitative functions with package-local inputs and a separate output directory. Published exports are byte-preserved copies. Figure 5(a) queries selected samples within the observed class and includes self-matches; Figure S1(a) uses label-blind unselected-FIT distance. These are intentionally distinct summaries.

## Main tables

| Table | Content | Evidence |
|---|---|---|
| 1 | Cohort counts and roles | `data/cohorts.json`, `data/samples.jsonl`, `D/cohorts.json` |
| 2 | Fixed-pool baseline metrics | `D/original/via_20261102/source_metrics.csv`, `source_method_means.csv` |
| 3 | Locked-threshold workload | `results/analysis/screening_workload_per_model.csv`, `screening_workload_summary.csv`; 15-nm rows only; backed by `D/endpoint_robustness/predictions.csv` and `seed_metrics.csv` |
| 4 | Endpoint contrasts | `D/endpoint_robustness/comparisons.csv`, `seed_metrics.csv`, `labels.csv`, `bootstrap_differences.npz` |

## Supplementary tables

| Table / LaTeX label | Content | Evidence / specification |
|---|---|---|
| S1 `tab:cal` | Calibration means | `D/original/via_20261102/source_method_means.csv` |
| S2 `tab:seeds` | Original six graph seeds | `D/original/via_20261102/source_metrics.csv` |
| S3 `tab:ci` | Original gate intervals | `D/original/via_20261102/source_bootstrap_intervals.csv` |
| S4 `tab:locked` | Original GCD locked points | `D/original/via_20261102/source_locked_operating_points.csv` |
| S5 `tab:repeat-locked` | Repeated-fit locked points | `D/repeats/locked_operating_points.csv` |
| S6 `tab:locked-ci` | Calibration+GCD transfer uncertainty | `D/original/via_robustness_20261102/locked_point_intervals.csv` |
| S7 `tab:repeat-all` | All 18 repeated fits | `D/repeats/all_metrics.csv` |
| S8 `tab:directions` | Ordered geometric candidates | Supplementary Method S2 and retained graph-building implementation; a method definition, not a results table |
| S9 `tab:lr-audit` | Scheduler accounting | `D/exposure_lr/scheduler_replay.csv`, `audit.json` |
| S10 `tab:coverage-controls` | All deterministic controls | `D/controls/all_metrics.csv`, `method_means.csv`, `contrasts.csv` |
| S11 `tab:tolerance` | Count-only tolerance support | `D/label_validity/threshold_counts.csv` |
| S12 `tab:connectivity-audit` | Four/eight-connectivity support | `D/label_validity/ab_counts.csv`, `ab_per_window.jsonl`, `ab_results.json` |
| S13 `tab:overlap-audit` | Correspondence overlap support | Same `D/label_validity/ab_*` records; supports are endpoint labels, not retrained performance |
| S14 `tab:endpoint-seeds` | Endpoint seed results | `D/endpoint_robustness/seed_metrics.csv`, `predictions.csv`, `calibration_thresholds.json` |
| S15 `tab:lineage` | Architecture inheritance/adaptations | Supplementary Method S2; retained implementation and original paper attribution |
| S16 `tab:label-support` | Near-15-nm exclusion support | `D/original/via_robustness_20261102/label_sensitivity_counts.csv`, `label_sensitivity_metrics.csv` |
| S17 `tab:coverage-budget` | Training/presentation budgets | `D/controls/plan.json`, `compute_costs.csv`, `D/exposure_lr/audit.json` |
| S18 `tab:selectionrepeats` | Repeated subset means | `D/repeats/subset_means.csv`, `policy_means.csv` |
| S19 `tab:repeat-contrasts` | Conditional/crossed contrasts | `D/repeats/contrasts.csv`, `results.json`, `plan.json` |

## Algorithm and audit-source access

`results/method_sources/` holds exact copies of the original pool-size, deterministic-selection, repeated-selection, repeated-analysis, mode-diagnostic, and exposure-loss audit scripts. They preserve the scientific procedure for inspection. Their original imports and workspace paths have not been silently rewritten; they are not advertised as runnable training entry points. Other original analysis sources remain with their archived output folders under `D/original/`, `D/endpoint_robustness/`, and `D/label_validity/`.

The S5 loss-coefficient interpretation is cumulative per window over all its presentations, followed by a within-class mean. Historical audit JSON is unchanged. E-S/E-L use 598/1,905 updates, and the two archived ratios must not be interpreted as means over 600 updates.
