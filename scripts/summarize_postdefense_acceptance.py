"""Summarize existing frozen results; no training or changes to core artifacts."""
from pathlib import Path
import argparse
import json

import numpy as np
import polars as pl

from intraday_volatility.postdefense import BASE, KEYS, digest, read_freeze, verify_hashes
from intraday_volatility.postdefense_train import checked_predictions
from report_fixed81_sample_heterogeneity import build_bootstrap_weights
from report_industry_existing_robustness import loss_matrices, bootstrap_statistics, inference


def summarize(root):
    frozen = read_freeze(root)
    gate = json.loads((root / "pilot_gate.json").read_text())
    assert gate["status"] == "passed" and gate["freeze_hash"] == digest(root / "freeze.json")
    out = root / "reports"
    histogram_path = out / 'gate_histograms.json'
    if histogram_path.exists():
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4))
        for item in json.loads(histogram_path.read_text())['results']:
            edges = np.array(item['bin_edges'])
            ax.plot((edges[:-1] + edges[1:]) / 2, item['equal_stock_frequency'],
                    label=f"{item['horizon']}m {item['model']} {item['scheme']} w{item['window']}")
        ax.set(xlabel='GRN gate value', ylabel='Equal-stock probability per 0.02 bin', xlim=(0, 1))
        ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(out / 'gate_distribution.png', dpi=160); plt.close(fig)
    resources = []
    for marker in sorted((root / "runs").glob("**/complete.json")):
        meta = json.loads(marker.read_text())
        verify_hashes({str(marker.parent / p): h for p, h in meta["hashes"].items()})
        model = json.loads((marker.parent / "model.json").read_text())
        audit = model["training"]
        audit = audit.get("training", audit)
        parameter_count = audit.get('parameter_count')
        if parameter_count is None and model['spec']['model'] == 'lstm':
            # Two PyTorch LSTMs, each with input/recurrent biases, then Linear(64,1).
            parameter_count = 4 * 128 * (model['spec']['channels'] + 128) + 8 * 128 + 4 * 64 * (128 + 64) + 8 * 64 + 65
        if model['spec']['model'] in ('ols', 'har'):
            parameter_count = model['spec']['width'] + 1
        resources.append({**{k: model['spec'][k] for k in ('pool', 'horizon', 'model', 'scheme', 'window')},
                          'reused': meta['reused'], 'seconds': meta['seconds'],
                          'peak_rss_gib': meta['peak_rss_bytes'] / 2**30,
                          'best_epoch_zero_based': audit.get('best_epoch'),
                          'selected_trees': audit.get('selected_trees'),
                          'parameter_count': parameter_count,
                          'linear_rank': audit.get('rank')})
    pl.DataFrame(resources).write_csv(out / 'training_audit_summary.csv')
    rows, cache = [], {}
    for marker in sorted((root / 'unseen').glob('window=*/complete.json')):
        meta = json.loads(marker.read_text())
        verify_hashes(meta['source_hashes'])
        verify_hashes({str(marker.parent / p): h for p, h in meta['hashes'].items()})
        frames = {p.stem: checked_predictions(pl.read_parquet(p)) for p in marker.parent.glob('*.parquet')}
        reference = frames['ols_unseen']
        for f in frames.values():
            checked_predictions(f, reference)
        pairs = [('ols_unseen', name) for name in frames if name != 'ols_unseen']
        pairs += [(f'{m}_universal', f'{m}_augmented') for m in ('ols', 'mlp', 'lstm')]
        for left, right in pairs:
            contrast = reference.select(KEYS).with_columns(*[
                pl.Series(metric, frames[left][metric].to_numpy() - frames[right][metric].to_numpy())
                for metric in ('qlike', 'log_mse')])
            dates, _, counts, values = loss_matrices(contrast, ['qlike', 'log_mse'])
            for block in frozen['config']['bootstrap_block_days']:
                key = (tuple(dates), block)
                if key not in cache:
                    cache[key] = build_bootstrap_weights(dates, block, 5000, 42)
                for metric in ('qlike', 'log_mse'):
                    stock, draws = bootstrap_statistics(values[metric], counts, cache[key])
                    rows.append(dict(window=int(marker.parent.name.split('=')[1]), left=left, right=right,
                                     metric=metric, block_days=block,
                                     **inference(float(stock.mean()), draws.mean(axis=1))))
    pl.DataFrame(rows).write_csv(out / 'p6_auxiliary_comparisons.csv')
    p6 = pl.read_csv(root / 'unseen/window=2/summary.csv')
    estimates = pl.read_csv(out / 'resource_estimates.csv')
    text = ['# Pilot audit', '',
            f"Verified jobs: {len(resources)}",
            f"Recorded time (minutes): {sum(r['seconds'] for r in resources)/60:.2f}",
            f"Peak RSS (GiB): {max(r['peak_rss_gib'] for r in resources):.3f}",
            f"Projected remaining time (hours): {estimates['estimated_remaining_same_horizon_seconds'].sum()/3600:.2f}",
            '', '## Held-out evaluation', '',
            '|模型|QLIKE|log-MSE|预测行数|', '|---|---:|---:|---:|']
    for r in p6.to_dicts():
        text.append(f"|{r['model']}|{r['qlike']:.6f}|{r['log_mse']:.6f}|{r['rows']}|")
    text.extend(["", "[Training resources](training_audit_summary.csv)",
                 "[Auxiliary comparisons](p6_auxiliary_comparisons.csv)"])
    if histogram_path.exists():
        text.append("![Gate distribution](gate_distribution.png)")
    (out / 'ACCEPTANCE.md').write_text('\n'.join(text) + '\n')
    (out / 'supplement_manifest.json').write_text(json.dumps(dict(script_hash=digest(Path(__file__)),
        freeze_hash=digest(root / 'freeze.json'), pilot_gate_hash=digest(root / 'pilot_gate.json'),
        files={p.name: digest(p) for p in (out / 'ACCEPTANCE.md', out / 'training_audit_summary.csv', out / 'p6_auxiliary_comparisons.csv')}), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=BASE / 'postdefense_v1')
    summarize(parser.parse_args().root)
