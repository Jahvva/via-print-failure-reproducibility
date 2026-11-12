"""Reproduce archived descriptive workload tables in a separate directory.

No fitting, new threshold selection, label changes, or bootstrap draws occur.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    for protected in ['results', 'models', 'data', 'runtime', 'figures']:
        parent = (ROOT / protected).resolve()
        if out == parent or parent in out.parents:
            parser.error('Output cannot be inside an archived package input directory.')
    if out.exists() and any(out.iterdir()):
        parser.error('Output directory must be empty to avoid replacing existing files.')
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'results/analysis/screening_workload.py'
    spec = importlib.util.spec_from_file_location('archived_workload', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = out
    module.main()
    checks = []
    for name in ['screening_workload_per_model.csv', 'screening_workload_summary.csv',
                 'screening_workload_verification.json']:
        archived = ROOT / 'results/analysis' / name
        regenerated = out / name
        same = archived.read_bytes() == regenerated.read_bytes()
        # JSON objects and CSV rows are the numerical comparison when newlines differ by OS.
        if name.endswith('.json'):
            semantic_equal = json.loads(archived.read_text()) == json.loads(regenerated.read_text())
        else:
            import csv
            with archived.open(newline='', encoding='utf-8-sig') as a, regenerated.open(newline='', encoding='utf-8-sig') as b:
                semantic_equal = list(csv.DictReader(a)) == list(csv.DictReader(b))
        checks.append({'file': name, 'byte_identical': same, 'content_identical': semantic_equal,
                       'archived_sha256': hashlib.sha256(archived.read_bytes()).hexdigest(),
                       'regenerated_sha256': hashlib.sha256(regenerated.read_bytes()).hexdigest()})
    result = {'status': 'PASS' if all(x['content_identical'] for x in checks) else 'FAIL',
              'scope': 'Archived counts, fixed thresholds, and descriptive fractions only.', 'checks': checks}
    (out / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(result['status'])
    if result['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
