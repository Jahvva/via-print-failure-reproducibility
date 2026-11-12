# Copied inference dependencies

The `GNN_HSD_reproduction/src/via/` modules and `GNN_HSD/src/model.py` are exact
copies listed in the release QA copy manifest. The directory relationship is
intentional: the archived layout adapter imports its sibling GNN_HSD encoder.
Use the package-root `predict.py`; no experiment runner is imported or executed.

`predict.py` reproduces the archived RegularizedG3 constructor/forward from
`tools/run_ilt_proxy_fpr_round2.py`, uses the original cache tensor slicing, and
uses the original GEOM descriptor calculation and FIT-only saved transformations.
Unused historical readout classes remain in their copied dependency modules;
the CLI constructs only ScratchG3/RegularizedG3 with N4 and the saved GEOM models.

`archived_environment.lock.txt` and `archived_build_environment.txt` record the
historical environment. They are provenance, not a universal installation recipe.
The verified inference environment and measured numerical agreement are recorded
in the release QA report. Default inference is CPU; choose `--device cuda:0` to
use a compatible GPU. The CLI never calls training, simulation, model selection,
threshold calibration, or the old LAST entry point.

## Inference environment

The replay was tested in the existing WSL Ubuntu 22.04 / Python 3.10 environment,
with PyTorch 2.0.1+cu118, torch-geometric 2.4.0, NumPy 1.24.4, SciPy 1.10.1 and
scikit-learn 1.7.2. The latter is required by imports in unchanged dependency
modules; the prediction CLI does not fit a scikit-learn model. The exact runtime
version and replay results are reported in `inference_verification.json`.

For a separate Python 3.10 environment, the dependency installation commands are:

```bash
python -m venv .venv-inference
source .venv-inference/bin/activate
python -m pip install torch==2.0.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r runtime/requirements-inference.txt
python predict.py --list-models
python predict.py --model-id SMALL_s20261003 --cohort GCD_development_review --output ../reproduced-inference/small_gcd.csv --device cpu
```

These commands describe the measured dependencies; a clean installation was not
performed as part of release preparation. CPU inference uses the same installed
PyTorch wheel. GPU execution requires a compatible NVIDIA driver and hardware;
cross-device bitwise identity is not promised. Do not install the separate modern
figure requirements into this historical inference environment. If
`CUBLAS_WORKSPACE_CONFIG` is set externally, it must equal `:4096:8`; the CLI rejects
a conflicting value and sets that value only when the variable is absent.

The verified input interface is the bundled archived graph cache and three
named evaluation cohorts. It does not construct graphs from new layouts,
regenerate simulation labels, retrain models, or select deployment thresholds.
Output directories are created outside this immutable package. Existing output
files are rejected. The original 15 nm label and 14/16 nm endpoint models remain
separate explicit model IDs.
