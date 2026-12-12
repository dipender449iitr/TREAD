#!/usr/bin/env python3
"""Generate or verify SHA-256 checksums for the replication package."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'SHA256SUMS.txt'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def package_files():
    return {
        path.relative_to(ROOT).as_posix(): path
        for path in ROOT.rglob('*')
        if path.is_file() and path != MANIFEST
        and '.git' not in path.relative_to(ROOT).parts
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generate', action='store_true',
                        help='Create the checksum manifest for the finalized package.')
    args = parser.parse_args()
    files = package_files()

    if args.generate:
        MANIFEST.write_text(''.join(
            f'{sha256(files[rel])}  {rel}\n' for rel in sorted(files)
        ), encoding='utf-8')
        print(f'Generated SHA256SUMS.txt for {len(files)} files.')
        return 0

    if not MANIFEST.is_file():
        print('ERROR: SHA256SUMS.txt is missing.', file=sys.stderr)
        return 1

    expected = {}
    for number, line in enumerate(MANIFEST.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        digest, sep, rel = line.partition('  ')
        path = PurePosixPath(rel)
        if (not sep or not re.fullmatch(r'[0-9a-fA-F]{64}', digest)
                or not rel or path.is_absolute() or '..' in path.parts
                or path.as_posix() != rel or rel == MANIFEST.name
                or rel in expected):
            print(f'ERROR: Invalid or duplicate entry on manifest line {number}.',
                  file=sys.stderr)
            return 1
        expected[rel] = digest.lower()
    if not expected:
        print('ERROR: SHA256SUMS.txt contains no file entries.', file=sys.stderr)
        return 1

    missing = sorted(expected.keys() - files.keys())
    unexpected = sorted(files.keys() - expected.keys())
    common = sorted(expected.keys() & files.keys())
    modified = [rel for rel in common if sha256(files[rel]) != expected[rel]]

    for rel in missing:
        print('MISSING:', rel)
    for rel in modified:
        print('MODIFIED:', rel)
    for rel in unexpected:
        print('UNEXPECTED:', rel)

    print(f'Checked {len(common)} files; verified {len(common) - len(modified)}; '
          f'missing {len(missing)}; modified {len(modified)}; '
          f'unexpected {len(unexpected)}.')
    if missing or modified or unexpected:
        print('FAIL: Package checksum verification failed.')
        return 1
    print('PASS: All package files match SHA256SUMS.txt.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
