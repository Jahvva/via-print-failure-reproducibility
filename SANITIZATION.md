# Provenance note: sanitized audit record

One archived file was edited when this repository tree was created from the
frozen release candidate, and only to remove a workstation-specific path:

| Item | Value |
|---|---|
| File | `results/source_data/exposure_lr/audit.json` |
| Field | `runtime.scheduler_source` |
| Original value | `/home/shanx/GNN_HSD_reproduction_20260923/venv/lib/python3.10/site-packages/torch/optim/lr_scheduler.py` |
| Published value | `/opt/envs/inference/lib/python3.10/site-packages/torch/optim/lr_scheduler.py` |
| Original SHA-256 | `487efa69b0baa827ad783d03ecb66fb58fc0d7874eed105dbfda6e79a98b53c9` |
| Published SHA-256 | `6556e233567cc9cadab7b7cb16b7597ad3075e5288323249ba180646d8e9e47e` |

Nothing else in the file was changed: the recorded milestone indices, learning
rates, update counts and derived statistics are byte-identical apart from that
path string. `MANIFEST.json` carries the published hash. The unmodified
original remains in the internal release candidate and is not part of this
repository.
