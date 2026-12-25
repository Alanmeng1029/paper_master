"""Inference-only empirical GRN gate distributions from completed checkpoints."""
import argparse
import datetime
import json
from pathlib import Path
import resource

import numpy as np
import torch

from intraday_volatility.postdefense import BASE, context, stock_features, digest, verify_hashes
from intraday_volatility.postdefense_train import load_model, split_for_neural


def run(root):
    torch.set_num_threads(1)
    edges = np.linspace(0, 1, 51)
    result = []
    for marker in sorted((root / 'runs').glob('**/complete.json')):
        meta = json.loads(marker.read_text())
        spec = json.loads((marker.parent / 'model.json').read_text())['spec']
        if spec['model'] not in ('grn', 'attention_grn'):
            continue
        verify_hashes({str(marker.parent / p): h for p, h in meta['hashes'].items()})
        frozen, codes, keys, channels, zero = context(root, spec)
        calendar = [datetime.date.fromisoformat(d) for d in frozen['calendar']]
        start, end, finish = frozen['windows'][spec['window']]
        model, stats = load_model(marker.parent / 'checkpoints', spec)
        frequencies = []
        for i, code in enumerate(codes):
            frame = stock_features(spec, code, i, keys, channels, zero)
            parts, _ = split_for_neural(frame, calendar, start, end, finish, 240 // spec['horizon'], frozen['config']['validation_days'])
            x = parts['test'].select(spec['feature_columns']).to_numpy()
            count = np.zeros(50, dtype=np.int64)
            with torch.no_grad():
                for offset in range(0, len(x), 512):
                    v = torch.tensor((x[offset:offset+512] - stats['x_mean']) / np.sqrt(stats['x_variance']), dtype=torch.float32)
                    _, _, gate = model(v, diagnostics=True)
                    values = gate.numpy()
                    assert np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1
                    count += np.histogram(values, edges)[0]
            assert count.sum() == len(x) * spec['sequence_length'] * 64
            frequencies.append(count / count.sum())
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 8 * 2**30:
                raise RuntimeError('gate diagnostics exceeded RSS budget')
        result.append(dict(model=spec['model'], scheme=spec['scheme'], horizon=spec['horizon'], window=spec['window'],
                           stocks=codes, bin_edges=edges.tolist(), stock_frequencies=np.array(frequencies).tolist(),
                           equal_stock_frequency=np.mean(frequencies, axis=0).tolist(),
                           checkpoint_hash=meta['hashes']['checkpoints/weights.pt']))
        print(json.dumps(dict(model=spec['model'], scheme=spec['scheme'], status='gate_histogram_complete')), flush=True)
    out = root / 'reports/gate_histograms.json'
    out.write_text(json.dumps(dict(freeze_hash=digest(root / 'freeze.json'), script_hash=digest(Path(__file__)),
                                   interpretation='All eligible OOS rows and hidden-state gates; average within stock then equally across stocks; not cluster weights or causal effects',
                                   results=result), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=BASE / 'postdefense_v1')
    run(p.parse_args().root)
