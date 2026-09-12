"""Fail-closed content verification for fixed81 completed-window reuse."""
import hashlib
from pathlib import Path


WINDOW_FILES = frozenset({'predictions.parquet', 'models.json', 'sample_audit.json'})


def verify_identity(saved, requested):
    if saved != requested:
        raise ValueError('resume refused: code, input, configuration, runtime or scope changed')


def verify_window(root: Path, hashes):
    if set(hashes) != WINDOW_FILES:
        raise ValueError('incomplete or unexpected window output hash inventory')
    for name, expected in hashes.items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'corrupt completed window: {path}')
