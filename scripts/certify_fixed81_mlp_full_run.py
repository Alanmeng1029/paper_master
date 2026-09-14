"""Correct the legacy MLP bounded flag after proving full sample coverage."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from intraday_volatility.fixed81_checkpoint import verify_window
from intraday_volatility.io import atomic_json


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--config', type=Path, default=Path('configs/author_v3_mlp_mps.yaml'))
    args = parser.parse_args()
    manifest_file = args.run / 'manifest.json'
    validation_file = args.run / 'validation.json'
    manifest = json.loads(manifest_file.read_text())
    validation = json.loads(validation_file.read_text())
    config = yaml.safe_load(args.config.read_text())
    audits = json.loads((args.run / 'window_audit.json').read_text())

    if not manifest.get('bounded'):
        raise ValueError('run is not marked bounded; no correction required')
    expected_indices = list(range(5))
    identity = manifest['identity']
    checks = {
        'fixed_members_81': manifest['fixed_members'] == validation['stocks'] == len(identity['codes']) == 81,
        'five_windows': manifest['windows'] == validation['windows'] == len(audits) == 5,
        'all_window_indices': manifest.get('window_indices') == expected_indices,
        'identity_window_indices': identity.get('window_indices') == expected_indices,
        'formal_epoch_cap': identity['epochs'] == int(config['mlp_epochs']),
        'not_refit': manifest['refit'] is False,
        'full_validation': validation['all_split_masks_verified'] and validation['restored_best_weights_verified'],
        'mps_no_fallback': manifest['device'] == 'mps' and not manifest['cpu_fallback'],
    }
    if not all(checks.values()):
        raise ValueError(f'full-run certification failed: {checks}')
    for audit in audits:
        verify_window(args.run / f"window={audit['window']}", audit['output_hashes'])
    if sum(row['rows'] for row in audits) != manifest['rows'] or validation['rows'] != manifest['rows']:
        raise ValueError('root and window row totals differ')

    original_hash = digest(manifest_file)
    correction = {
        'asset': 'fixed81_mlp_bounded_metadata_correction_v1',
        'original_manifest_hash': original_hash,
        'reason': 'legacy producer treated execution batch-size override as a sample bound',
        'checks': checks,
        'rows': manifest['rows'],
        'window_output_hashes': {str(row['window']): row['output_hashes'] for row in audits},
        'validation_hash': digest(validation_file),
        'script_hash': digest(Path(__file__)),
    }
    correction_file = args.run / 'metadata_correction.json'
    atomic_json(correction, correction_file)
    manifest['bounded'] = False
    manifest['bounded_definition'] = 'stock/window restriction or reduced formal epoch cap'
    manifest['metadata_correction'] = {
        'file': correction_file.name,
        'sha256': digest(correction_file),
        'original_manifest_hash': original_hash,
    }
    atomic_json(manifest, manifest_file)
    print(json.dumps({'run': str(args.run), 'bounded': False, 'checks': checks}))


if __name__ == '__main__':
    main()
