#!/usr/bin/env python3
"""Verify benchmark dataset checksums against the run manifest."""

from pathlib import Path
import json, hashlib, argparse, sys

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument(
    '--data-root',
    default=str(ROOT/'Full Dataset-MSR')
)
args = parser.parse_args()

base = Path(args.data_root)

expected = json.loads(
    (ROOT/'results/archived_experiment/run_manifest.json').read_text()
)['input_hashes']

issues = []

for key, digest in expected.items():
    family, project = key.split('/', 1)

    candidates = [
        p for p in base.rglob('*.csv')
        if p.stem.lower() == project.lower()
        and p.parent.name.lower() == family.lower()
    ]

    if len(candidates) != 1:
        issues.append(
            f'{key}: expected exactly one CSV in matching '
            f'family folder; got {len(candidates)}'
        )
        continue

    actual = hashlib.sha256(candidates[0].read_bytes()).hexdigest()

    if actual != digest:
        issues.append(
            f'{key}: SHA256 mismatch '
            f'(expected {digest}, observed {actual})'
        )
    else:
        print('OK', key)

print('Compared', len(expected), 'recorded project hashes')

if issues:
    for msg in issues:
        print('ERROR', msg, file=sys.stderr)
    sys.exit(1)

print('PASS: all dataset checksums match the run manifest.')
