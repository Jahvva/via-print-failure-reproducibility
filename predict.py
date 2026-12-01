"""Explicit-model inference using copied terminal weights; no fitting or selection.

Supports all 50 original baseline/control/endpoint models plus the 39 peer-baseline,
stepwise-ablation, and tolerance-agile PD-GNN checkpoints listed in model_manifest.csv.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'runtime/GNN_HSD_reproduction'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
COHORTS = ('calibration', 'AES_spatial_review', 'GCD_development_review')
TOL_GRID = (13, 14, 15, 16, 17, 18, 19, 20)


def manifest():
    with (ROOT / 'model_manifest.csv').open(encoding='utf-8', newline='') as f:
        return {r['model_id']: r for r in csv.DictReader(f)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Bank:
    """Equivalent cache access to archived G3/W0 and auxiliary baseline caches."""

    def __init__(self):
        import numpy as np
        import torch
        from torch_geometric.data import Data
        data = ROOT / 'data'
        m = json.loads((data / 'manifest.json').read_text(encoding='utf-8'))
        assert sha(data / 'graph_cache.npz') == m['graph_contract']['cache_sha256']
        assert sha(data / 'samples.jsonl') == m['samples_sha256']
        assert sha(data / 'cohorts.json') == m['active_cohorts_sha256']
        self.rows = {r['id']: r for r in map(json.loads, (data / 'samples.jsonl').read_text(encoding='utf-8').splitlines())}
        self.cohorts = json.loads((data / 'cohorts.json').read_text(encoding='utf-8'))
        self.graphs = self._load_npz(data / 'graph_cache.npz')
        self.aux_caches = {}
        self.descriptor_cache = {}

    def _load_npz(self, npz_path):
        import numpy as np
        import torch
        from torch_geometric.data import Data
        out = {}
        with np.load(npz_path, allow_pickle=False) as archive:
            a = {key: archive[key] for key in archive.files}
            for k, i in enumerate(a['ids'].tolist()):
                n, m = map(int, a['node_ptr'][k:k + 2])
                e, f = map(int, a['edge_ptr'][k:k + 2])
                out[i] = Data(
                    x=torch.from_numpy(a['x'][n:m].copy()),
                    edge_index=torch.from_numpy(a['edge_index'][:, e:f].copy()),
                    edge_type=torch.from_numpy(a['edge_type'][e:f].copy()),
                    edge_attr=torch.from_numpy(a['edge_attr'][e:f].copy()),
                    y=torch.tensor([self.rows[i]['nominal_label']], dtype=torch.long),
                )
        return out

    def get_graph_map(self, cache_key='g3_w0'):
        if cache_key == 'g3_w0':
            return self.graphs
        if cache_key not in self.aux_caches:
            data = ROOT / 'data'
            aux_meta = json.loads((data / 'auxiliary_graph_caches.json').read_text(encoding='utf-8'))
            fname = f'active_{cache_key}_graphs.npz'
            assert sha(data / fname) == aux_meta[fname]
            self.aux_caches[cache_key] = self._load_npz(data / fname)
        return self.aux_caches[cache_key]

    def batch(self, ids, device, cache_key='g3_w0'):
        from torch_geometric.data import Batch
        gmap = self.get_graph_map(cache_key)
        return Batch.from_data_list([gmap[i] for i in ids]).to(device)

    def descriptors(self, ids):
        import numpy as np
        from src.via.error_geometry import descriptor
        values = []
        names = None
        for i in ids:
            if i not in self.descriptor_cache:
                self.descriptor_cache[i] = descriptor(self.rows[i]['records'], self.graphs[i], 2048.)
            v = self.descriptor_cache[i]
            if names is None:
                names = sorted(v)
            assert names == sorted(v)
            values.append([v[n] for n in names])
        return np.asarray(values, dtype=float), names


def build_model(seed, device):
    """Exact RegularizedG3 constructor/forward from run_ilt_proxy_fpr_round2.py."""
    import torch
    from src.via.ilt_proxy_ce import ScratchG3

    class RegularizedG3(ScratchG3):
        def __init__(self, seed):
            super().__init__(seed)
            self.dropout = torch.nn.Dropout(.25)

        def forward(self, batch):
            features = self.features(batch)
            hidden = torch.relu(self.head.bn(self.head.linear(features)))
            return self.head.output(self.dropout(hidden))

    return RegularizedG3(seed).to(device)


def configure():
    import torch
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise RuntimeError('CUBLAS_WORKSPACE_CONFIG must be :4096:8, matching the archived deterministic configuration')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def predict(info, ids, bank, device='cpu', tolerance_nm=15):
    import numpy as np
    import torch
    path = ROOT / info['checkpoint']
    if sha(path) != info['checkpoint_sha256']:
        raise ValueError('Checkpoint hash mismatch')
    fam = info['family']
    if fam == 'GEOM_LR':
        x, names = bank.descriptors(ids)
        with np.load(path, allow_pickle=False) as a:
            assert names == a['names'].tolist()
            score = ((((x - a['center']) / a['scale'])[:, a['active']] @ a['coef'].T) + a['intercept']).reshape(-1)
        return None, score

    state = torch.load(path, map_location='cpu', weights_only=True)
    step = state['step'] if 'step' in state else state['steps']
    assert int(step) == int(info['optimizer_updates'])

    if fam == 'G3_W0_N4_REG_CE':
        model = build_model(int(info['seed']), device)
        assert sum(p.numel() for p in model.parameters()) == 220098
        model.load_state_dict(state['state_dict'], strict=True)
        model.eval()
        out = []
        with torch.inference_mode():
            for start in range(0, len(ids), 64):
                logits = model(bank.batch(ids[start:start + 64], device))
                assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
                out.append(logits.cpu().numpy())
        logits32 = np.concatenate(out, axis=0)
        margin64 = logits32[:, 1].astype(np.float64) - logits32[:, 0].astype(np.float64)
        return logits32, margin64

    if fam in ('PD_GNN_2REL', 'PD_GNN_3REL'):
        from src.via.physics_decomposed_gnn import PhysicsDecomposedGNN
        if tolerance_nm not in TOL_GRID:
            raise ValueError(f'--tolerance-nm must be in {TOL_GRID}')
        model = PhysicsDecomposedGNN(int(info['seed']), ambit_split=(fam == 'PD_GNN_3REL')).to(device)
        model.load_state_dict(state['state_dict'], strict=True)
        model.eval()
        t_idx = TOL_GRID.index(tolerance_nm)
        haz_list = []
        aux_pairs = []
        with torch.inference_mode():
            for start in range(0, len(ids), 64):
                heads = model.forward_heads(bank.batch(ids[start:start + 64], device))
                haz = heads['hazard'][:, t_idx].cpu().numpy().astype(np.float64)
                zt = heads['z_topo'].cpu().numpy()
                dh = heads['d_hat_nm'].cpu().numpy()
                haz_list.append(haz)
                aux_pairs.append(np.stack([zt, dh], axis=1))
        return np.concatenate(aux_pairs, axis=0), np.concatenate(haz_list, axis=0)

    from src.via.peer_baselines import MODEL_SPECS, build_peer_model, render_native_batch
    spec = MODEL_SPECS[fam]
    model = build_peer_model(fam, int(info['seed']), device)
    model.load_state_dict(state['state_dict'], strict=True)
    model.eval()
    out = []
    bsize = 16 if spec['kind'] == 'cnn' else 64
    with torch.inference_mode():
        for start in range(0, len(ids), bsize):
            chunk = ids[start:start + bsize]
            if spec['kind'] == 'cnn':
                inp = render_native_batch([bank.rows[i]['records'] for i in chunk]).to(device)
                logits = model(inp)
            else:
                logits = model(bank.batch(chunk, device, cache_key=spec['cache']))
            assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
            out.append(logits.cpu().numpy())
    logits32 = np.concatenate(out, axis=0)
    margin64 = logits32[:, 1].astype(np.float64) - logits32[:, 0].astype(np.float64)
    return logits32, margin64


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list-models', action='store_true')
    parser.add_argument('--model-id')
    parser.add_argument('--cohort', choices=COHORTS, default='GCD_development_review')
    parser.add_argument('--tolerance-nm', type=int, default=15,
                        help='Boundary tolerance in {13..20} nm when running PD-GNN hazard models.')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    models = manifest()
    if args.list_models:
        print('\n'.join(models))
        return
    if args.model_id not in models:
        parser.error('--model-id must identify one listed model')
    if args.output is None:
        parser.error('--output is required; archived outputs are never overwritten')
    destination = args.output.resolve()
    if ROOT.resolve() in destination.parents:
        parser.error('Choose an output path outside the immutable release package')
    if destination.exists():
        parser.error('Output exists; choose a new path')
    destination.parent.mkdir(parents=True, exist_ok=True)
    configure()
    bank = Bank()
    info = models[args.model_id]
    ids = bank.cohorts[args.cohort]
    logits, margins = predict(info, ids, bank, args.device, tolerance_nm=args.tolerance_nm)
    threshold = float(info['threshold98'])
    if info['family'] in ('PD_GNN_2REL', 'PD_GNN_3REL') and args.tolerance_nm != 15:
        cal_json = json.loads((ROOT / info['threshold_source']).read_text(encoding='utf-8'))
        threshold = float(cal_json['locked_thresholds98'].get(str(args.tolerance_nm), threshold))
    with destination.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model_id', 'cohort', 'id', 'logit0_float32', 'logit1_float32', 'margin64', 'threshold98', 'flagged'])
        for k, i in enumerate(ids):
            pair = ['', ''] if logits is None else [float(v) for v in logits[k]]
            w.writerow([args.model_id, args.cohort, i, *pair, float(margins[k]), threshold, int(margins[k] >= threshold)])
    print(f'{len(ids)} predictions written to {destination}; no threshold recalibration or model fitting.')


if __name__ == '__main__':
    main()
