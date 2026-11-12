from pathlib import Path
import importlib.util
import json
import sys

root = Path(__file__).resolve().parents[2]
project = root / 'GNN_HSD_reproduction'
exp = project / 'via_experiment' / 'aes_data_scale_refit_20261030'
print('Python:', sys.version.split()[0])
print('Packages:', {n: importlib.util.find_spec(n) is not None for n in ['matplotlib', 'numpy', 'scipy', 'PIL', 'sklearn']})

def shape(obj, depth=0):
    if isinstance(obj, dict):
        return {k: shape(v, depth+1) if depth < 2 else (f'dict({len(v)})' if isinstance(v, dict) else f'list({len(v)})' if isinstance(v, list) else v)
                for k, v in list(obj.items())[:12]}
    if isinstance(obj, list):
        return {'length': len(obj), 'first': shape(obj[0], depth+1) if obj else None}
    return obj

for rel in ['runs/LARGE_s20261003/calibration_predictions.json',
            'runs/LARGE_s20261003/summary.json', 'results.json',
            '../aes_expansion_20261029/data_manifest.json']:
    f = exp / rel
    obj = json.loads(f.read_text(encoding='utf-8'))
    print('\nINPUT:', rel)
    print(json.dumps(shape(obj), ensure_ascii=True, indent=2)[:10500])
