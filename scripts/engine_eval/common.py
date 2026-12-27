"""Content identity and durable IO for the additional engine-policy diagnostic."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / 'vendor'))


def project_root():
    for p in REPO.parents:
        if (p / 'INSPIRE.md').is_file() and (p / 'runtime').is_dir() and (p / 'artifacts').is_dir():
            return p
    raise RuntimeError('Canonical project root unavailable')


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def strict_json(text):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError('Duplicate JSON key: ' + k)
            result[k] = v
        return result
    def bad(value):
        raise ValueError('Nonfinite JSON: ' + value)
    return json.loads(text, object_pairs_hook=pairs, parse_constant=bad)


def load(path):
    return strict_json(Path(path).read_text())


def lines(path):
    if not Path(path).exists():
        return []
    return [strict_json(s) for s in Path(path).read_text().splitlines() if s.strip()]


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        f.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    sync_dir(path.parent)


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(canonical(value) + '\n')
        f.flush()
        os.fsync(f.fileno())
    sync_dir(path.parent)


def write_lines(path, values):
    path = Path(path)
    with path.open('x') as f:
        for value in values:
            f.write(canonical(value) + '\n')
        f.flush()
        os.fsync(f.fileno())
    sync_dir(path.parent)


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def code_hashes():
    return {str(p.relative_to(REPO)): sha(p) for p in sorted(REPO.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts}


def verify_files(root, expected):
    for name, expected_hash in expected.items():
        if sha(Path(root) / name) != expected_hash:
            raise ValueError('Content drift: ' + name)

