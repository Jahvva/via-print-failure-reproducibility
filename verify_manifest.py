"""Check every packaged file against MANIFEST.json; standard library only."""
import hashlib
import json
from pathlib import Path, PurePosixPath

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'MANIFEST.json').read_text(encoding='utf-8'))
failures = []
for row in manifest['files']:
    name = PurePosixPath(row['path'])
    if name.is_absolute() or '..' in name.parts or '\\' in row['path']:
        raise ValueError('Unsafe manifest path')
    path = root / name
    if not path.is_file():
        failures.append({'path': str(name), 'reason': 'missing'})
        continue
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    if path.stat().st_size != row['bytes'] or digest.hexdigest() != row['sha256']:
        failures.append({'path': str(name), 'reason': 'size or SHA-256 mismatch'})
print(json.dumps({'checked': len(manifest['files']), 'failures': failures}, indent=2))
raise SystemExit(bool(failures))
