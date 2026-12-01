# Current manuscript evidence map

Numbers below correspond to the upgraded manuscript (**Physics-Decomposed Geometry-Aware Graph Learning for Tolerance-Agile Nominal Via Print-Failure Screening**, `v1.1.1`). Paths are relative to this package; `D` abbreviates `results/source_data/`.

## Figures

| Figure | Editable source / plotting function | Evidence inputs | Vector exports |
|---|---|---|---|
| 1 Geometry-to-graph schematic | `figures/geometry_to_graph.py` | Conceptual illustration | `figures/published/geometry_to_graph.{pdf,svg}` |
| 2 Predictor/supervision workflow | `figures/workflow_source.tex` | Method definition (TikZ) | Built in `Paper.tex` |
| 3 Peer baselines, ablations & GPU efficiency | `figures/plot_figures.py::peer_baselines_ablation` | `D/external_baselines/{method_summary,seed_metrics,paired_contrasts_vs_g3_large,efficiency_complete}.csv` | `figures/published/peer_baselines_ablation.{pdf,svg}` |
| 4 Pool-size comparison and seed summary | `::performance_seed_summary` | `D/original/via_20261102/{source_metrics,source_bootstrap_intervals}.csv` | `figures/published/performance_seed_summary.{pdf,svg}` |
| 5 Conditional pool-size contrasts | `::conditional_uncertainty` | `D/original/via_robustness_20261102/paired_differences.csv` | `figures/published/main_uncertainty.{pdf,svg}` |
| 6 Selection-distance and C1/C2/E-S/E-L controls | `::controls` | `D/controls/{geometry_selection_audit.json,contrasts.csv,all_metrics.csv}` | `figures/published/coverage_exposure_controls.{pdf,svg}` |
| 7 Multi-tolerance `PD-GNN`, small-pool AP & clamped contour error | `::physics_decomposed_results` | `D/physics_decomposed/{multitolerance_zero_retrain_vs_dedicated,main_15nm_summary,seed_metrics_15nm,boundary_distance_bins}.csv`, `D/original/via_20261102/source_metrics.csv` | `figures/published/physics_decomposed_results.{pdf,svg}` |
| 8 Binary ROC curves and transferred points | `::threshold_transfer` | `D/original/via_20261102/{source_gcd_roc_curves,source_locked_operating_points}.csv` | `figures/published/threshold_transfer.{pdf,svg}` |
| S1 Coverage and observed modes | `::geometry_modes` | `D/repeats/{geometry_coverage,FIT_mode_coverage}.csv` | `figures/published/geometry_mode_coverage.{pdf,svg}` |
| S2 Eighteen repeated fits | `::repeat_performance` | `D/repeats/all_metrics.csv` | `figures/published/selection_repeat_performance.{pdf,svg}` |

## Main tables

| Table | Label | Content | Evidence |
|---|---|---|---|
| 1 | `tab:data` | Cohort counts and roles | `data/cohorts.json`, `data/samples.jsonl`, `D/cohorts.json` |
| 2 | `tab:peer-ablation` | Peer baselines, ablations & GPU efficiency (15 nm) | `D/external_baselines/{method_summary,efficiency_complete}.csv` |
| 3 | `tab:main` | Fixed-pool binary GNN & GEOM-LR baselines | `D/original/via_20261102/{source_metrics,source_method_means}.csv` |
| 4 | `tab:pd-gnn-multitolerance` | Single-suite `PD-GNN` (`14–17 nm`) vs dedicated 14/15/16-nm binary GNNs | `D/physics_decomposed/multitolerance_zero_retrain_vs_dedicated.csv` |
| 5 | `tab:workload` | Locked-threshold baseline screening workload | `results/analysis/screening_workload_summary.csv` |
| 6 | `tab:endpoint-contrasts` | Dedicated binary 14/15/16-nm pool-size contrasts | `D/endpoint_robustness/{comparisons,seed_metrics}.csv` |

## Supplementary tables

| Table / LaTeX label | Content | Evidence / specification |
|---|---|---|
| S1 `tab:cal` | Original calibration means | `D/original/via_20261102/source_method_means.csv` |
| S2 `tab:seeds` | Original six graph seeds | `D/original/via_20261102/source_metrics.csv` |
| S3 `tab:ci` | Calibration gate intervals | `D/original/via_20261102/source_bootstrap_intervals.csv` |
| S4 `tab:locked` | Original GCD locked operating points | `D/original/via_20261102/source_locked_operating_points.csv` |
| S5 `tab:repeat-locked` | Repeated-fit locked operating points | `D/repeats/locked_operating_points.csv` |
| S6 `tab:locked-ci` | Calibration+GCD transfer uncertainty | `D/original/via_robustness_20261102/locked_point_intervals.csv` |
| S7 `tab:repeat-all` | All 18 repeated fits | `D/repeats/all_metrics.csv` |
| S8 `tab:directions` | Ordered directional candidates | Supplementary Method S2 |
| S9 `tab:lr-audit` | Scheduler accounting | `D/exposure_lr/{scheduler_replay.csv,audit.json}` |
| S10 `tab:coverage-controls` | All deterministic controls | `D/controls/{all_metrics,method_means,contrasts}.csv` |
| S11 `tab:tolerance` | Count-only tolerance support | `D/label_validity/threshold_counts.csv` |
| S12 `tab:connectivity-audit` | Four/eight-connectivity audit | `D/label_validity/ab_counts.csv` |
| S13 `tab:overlap-audit` | Correspondence overlap support | `D/label_validity/ab_counts.csv` |
| S14 `tab:endpoint-seeds` | Dedicated binary endpoint seed results | `D/endpoint_robustness/seed_metrics.csv` |
| S15 `tab:lineage` | Architecture lineage and scope | Supplementary Methods S2 & S9 |
| S16 `tab:label-support` | Near-15-nm exclusion support | `D/original/via_robustness_20261102/label_sensitivity_counts.csv` |
| S17 `tab:coverage-budget` | Training/presentation budgets | `D/controls/compute_costs.csv` |
| S18 `tab:selectionrepeats` | Repeated subset means | `D/repeats/{subset_means,policy_means}.csv` |
| S19 `tab:repeat-contrasts` | Conditional/crossed C2-minus-C1 contrasts | `D/repeats/contrasts.csv` |
| S20 `tab:peer-full` | Complete `BEST` and `S600` peer & ablation results | `D/external_baselines/method_summary.csv` |
| S21 `tab:peer-contrasts` | Paired 3,000-draw contrasts vs `G3-LARGE` | `D/external_baselines/paired_contrasts_vs_g3_large.csv` |
| S22 `tab:peer-workload` | Cross-paradigm locked-threshold screening workload | `D/external_baselines/screening_workload_all_methods.csv`, `D/physics_decomposed/physical_interpretability_diagnostics.csv` |
| S23 `tab:pd-gnn-15nm` | Complete 15-nm `PD-GNN` variants across all cohorts | `D/physics_decomposed/main_15nm_summary.csv` |
| S24 `tab:pd-gnn-contrasts` | Multi-tolerance & small-pool `PD-GNN` bootstrap contrasts | `D/physics_decomposed/{paired_contrasts_15nm,multitolerance_paired_contrasts}.csv` |
| S25 `tab:pd-gnn-diagnostics` | Monotonicity contradiction & contour `MAE`/topological AUROC | `D/physics_decomposed/{monotonicity_audit,physical_interpretability_diagnostics}.csv` |
