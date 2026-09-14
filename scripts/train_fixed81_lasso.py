"""Author LASSO with compact, Rust-verified lag expansion for fixed81.

The author tensor contains 20 trading days of own log RV and returns, oldest
first with channels interleaved. Expanding only an active train/test slice
avoids regenerating the same 960 columns for every rolling window. A fixed
Rust parity sample is required before fitting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import tempfile
import time
import warnings
import sys
import sklearn

import numpy as np
import polars as pl
from sklearn.linear_model import Lasso
import yaml

from intraday_volatility.fixed81_checkpoint import verify_identity, verify_window
from intraday_volatility.io import atomic_json, atomic_parquet


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CompactStock:
    """One stock's immutable base series and zero-copy rolling lag views."""

    def __init__(self, path: Path, lag_rows: int):
        frame = pl.read_parquet(path, columns=[
            'trade_date', 'ts_code', 'session', 'time_block', 'log_rv', 'return',
            'rv_zero_before_clip',
        ])
        self.code = frame['ts_code'][0]
        own = frame['log_rv'].to_numpy()
        returns = frame['return'].to_numpy()
        zero = frame['rv_zero_before_clip'].to_numpy()
        if not np.isfinite(own).all() or not np.isfinite(returns).all():
            raise ValueError(f'nonfinite compact source for {self.code}')
        self.lag_rows = lag_rows
        self.grid_rows = frame.height
        self.own_windows = np.lib.stride_tricks.sliding_window_view(own, lag_rows)[:-1]
        self.return_windows = np.lib.stride_tricks.sliding_window_view(returns, lag_rows)[:-1]
        self.eligible = (~zero[lag_rows - 1:-1]) & (~zero[lag_rows:])
        self.target = own[lag_rows:]
        self.keys = frame.slice(lag_rows - 1, frame.height - lag_rows).select(
            'trade_date', 'ts_code', 'session', 'time_block'
        ).with_columns(
            pl.Series('target_trade_date', frame['trade_date'][lag_rows:]),
            pl.Series('target_log_rv', self.target),
            pl.Series('sample_eligible', self.eligible),
        )
        expected = frame.height - lag_rows
        if not (len(self.own_windows) == len(self.return_windows) == len(self.eligible)
                == len(self.target) == self.keys.height == expected):
            raise ValueError(f'compact alignment failure for {self.code}')

    def offsets(self, raw_start: int, raw_end: int) -> tuple[int, int]:
        left = raw_start - (self.lag_rows - 1)
        right = raw_end - (self.lag_rows - 1)
        if left < 0 or right > len(self.eligible) or left >= right:
            raise ValueError(f'invalid compact slice for {self.code}: {left}:{right}')
        return left, right

    def retained(self, left: int, right: int) -> int:
        return int(self.eligible[left:right].sum())

    def matrix(self, left: int, right: int, eligible_only: bool = True) -> np.ndarray:
        mask = self.eligible[left:right] if eligible_only else slice(None)
        own = self.own_windows[left:right][mask]
        returns = self.return_windows[left:right][mask]
        result = np.empty((len(own), 2 * self.lag_rows), dtype=np.float64)
        result[:, 0::2] = own
        result[:, 1::2] = returns
        return result

    def targets(self, left: int, right: int) -> np.ndarray:
        return self.target[left:right][self.eligible[left:right]]

    def selected_keys(self, left: int, right: int) -> pl.DataFrame:
        return self.keys.slice(left, right - left).filter(pl.col('sample_eligible'))


def verify_rust_parity(binary: Path, observation: Path, market: Path, horizon: int,
                       zero_policy: str, stock: CompactStock, columns: list[str],
                       raw_start: int) -> None:
    """Require exact compact/Rust equality on a fixed production slice."""
    with tempfile.TemporaryDirectory(prefix='fixed81-lasso-parity-') as name:
        output = Path(name) / 'features.parquet'
        subprocess.run([
            str(binary), '--input', str(observation), '--market-input', str(market),
            '--output', str(output), '--horizon', str(horizon), '--model', 'lasso',
            '--scheme', 'universal', '--zero-policy', zero_policy,
        ], check=True, capture_output=True)
        left, _ = stock.offsets(raw_start, raw_start + 32)
        actual = pl.scan_parquet(output).slice(left, 32).collect()
        expected = stock.matrix(left, left + 32, eligible_only=False)
        np.testing.assert_array_equal(actual.select(columns).to_numpy(), expected)
        expected_keys = stock.keys.slice(left, 32).select(
            'trade_date', 'target_trade_date', 'ts_code', 'session', 'time_block',
            'target_log_rv', 'sample_eligible',
        )
        if not actual.select(expected_keys.columns).equals(expected_keys):
            raise ValueError('compact/Rust key, label or eligibility parity failure')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path('configs/author_v3.yaml'))
    parser.add_argument('--scheme', choices=['single', 'universal'], required=True)
    parser.add_argument('--horizon', type=int, choices=[10, 30, 60], default=30)
    parser.add_argument('--max-windows', type=int)
    parser.add_argument('--max-stocks', type=int)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--gram-precompute', action='store_true',
                        help='Use sklearn Gram precomputation after parity verification')
    parser.add_argument('--resume', action='store_true', help='Reuse only verified windows from this exact run')
    args = parser.parse_args()
    for limit in (args.max_windows, args.max_stocks):
        if limit is not None and limit < 1:
            raise ValueError('positive validation limits required')
    bounded = args.max_windows is not None or args.max_stocks is not None
    if bounded and args.output_root is None:
        raise ValueError('bounded run requires --output-root')

    project = args.config.resolve().parent.parent
    cfg = yaml.safe_load(args.config.read_text())
    root = project / cfg['artifact_root']
    horizon = args.horizon
    bins = 240 // horizon
    lag_rows = 20 * bins
    width = 2 * lag_rows
    columns = [f'f_{i:04}' for i in range(width)]
    obs = root / cfg.get('fixed_observation_directory', 'observations_fixed81') / f'horizon={horizon}'
    zero_policy = cfg.get('zero_rv_policy', 'retain')
    if zero_policy not in ('retain', 'origin-and-target'):
        raise ValueError('unsupported zero policy')
    members_file = root / 'reference/fixed_universe/members.parquet'
    members = pl.read_parquet(members_file)['ts_code'].sort().to_list()
    inventory = sorted(path.parent.name[6:] for path in obs.glob('stock=*/observations.parquet'))
    if len(members) != 81 or len(set(members)) != 81 or members != inventory:
        raise ValueError('fixed81 inventory mismatch')
    observation_manifest = json.loads((obs / 'manifest.json').read_text())
    if (observation_manifest.get('asset') != 'author_v3_fixed81_observations'
            or observation_manifest['config']['fixed_universe_id'] != cfg['fixed_universe']['id']
            or observation_manifest['config']['horizon_minutes'] != horizon):
        raise ValueError('wrong fixed81 observation asset')
    if zero_policy != 'retain' and observation_manifest['config'].get('zero_flag') != 'author_ffill_rv_equals_zero_before_clip_v1':
        raise ValueError('zero flag contract missing from observations')
    codes = members[:args.max_stocks] if args.max_stocks else members
    calendar = pl.read_parquet(root / 'reference/trading_calendar.parquet').filter(
        pl.col('is_observed_market_day')).sort('trade_date')['trade_date'].to_list()
    binary = project / 'rust/target/release/intraday-vol-features-v3-rust'
    market = obs / 'market_observations.parquet'
    first = 20 + int(cfg['initial_train_days'])
    starts = list(range(first, len(calendar), int(cfg['lasso_update_days'])))
    if args.max_windows is not None:
        starts = starts[:args.max_windows]
    if args.dry_run:
        print({'model': 'lasso', 'scheme': args.scheme, 'stocks': len(codes),
               'windows': len(starts), 'horizon': horizon,
               'first_origin': str(calendar[first]),
               'train_rows_per_stock': bins * int(cfg['lasso_train_days']),
               'temporary_X_bytes': 8 * width * bins * int(cfg['lasso_train_days'])
                    * (1 if args.scheme == 'single' else len(codes)),
               'feature_execution': 'compact lag views with exact Rust parity sample',
               'gram_precompute': args.gram_precompute,
               'zero_rv_policy': zero_policy})
        return

    destination = args.output_root or root / cfg.get(
        'fixed_experiment_directory', 'experiments_fixed81_reviewed'
    ) / f'horizon={horizon}/model=lasso/scheme={args.scheme}'
    if destination.exists() and not args.resume:
        raise ValueError(f'existing run cannot be overwritten: {destination}')
    inputs = [
        args.config.resolve(), Path(__file__).resolve(),
        project / 'src/intraday_volatility/fixed81_checkpoint.py', binary, market,
        members_file, obs / 'manifest.json', project / 'IntradayVoltility/hf_lasso.py',
        root / 'reference/trading_calendar.parquet',
        *[obs / f'stock={code}/observations.parquet' for code in members],
    ]
    hashes = {str(path): file_hash(path) for path in inputs}
    identity = {
        'content_hashes': hashes, 'codes': codes, 'max_windows': args.max_windows,
        'scheme': args.scheme, 'horizon': horizon, 'python': sys.version,
        'sklearn': sklearn.__version__, 'numpy': np.__version__,
        'zero_rv_policy': zero_policy,
        'feature_execution': 'compact_lag_views_rust_parity_v1',
        'gram_precompute': args.gram_precompute,
    }
    if destination.exists():
        verify_identity(json.loads((destination / 'run.json').read_text()).get('identity'), identity)
    else:
        destination.mkdir(parents=True)
    atomic_json({'status': 'running', 'bounded': bounded, 'identity': identity}, destination / 'run.json')

    started = time.perf_counter()
    stocks = {code: CompactStock(obs / f'stock={code}/observations.parquet', lag_rows) for code in codes}
    verify_rust_parity(binary, obs / f'stock={codes[0]}/observations.parquet', market,
                       horizon, zero_policy, stocks[codes[0]], columns, first * bins)
    all_predictions: list[pl.DataFrame] = []
    audits: list[dict] = []
    sample_audit: list[dict] = []

    for window, end in enumerate(starts):
        start = end - int(cfg['lasso_train_days'])
        finish = min(end + int(cfg['lasso_update_days']), len(calendar))
        train_raw = (start * bins, end * bins)
        test_raw = (end * bins, min(finish * bins, stocks[codes[0]].grid_rows - 1))
        ntrain = train_raw[1] - train_raw[0]
        ntest = test_raw[1] - test_raw[0]
        window_root = destination / f'window={window}'
        complete = window_root / 'complete.json'
        if complete.exists():
            saved = json.loads(complete.read_text())
            verify_window(window_root, saved['output_hashes'])
            expected = (str(calendar[start]), str(calendar[end]), ntrain, ntest)
            actual = (saved['train_start'], saved['first_test_origin'],
                      saved['train_rows_per_stock'], saved['test_rows_per_stock'])
            if actual != expected:
                raise ValueError('completed window disagrees with current time grid')
            audits.append(saved)
            all_predictions.append(pl.read_parquet(window_root / 'predictions.parquet'))
            sample_audit.extend(json.loads((window_root / 'sample_audit.json').read_text()))
            print({'window': window, 'status': 'reused_verified'}, flush=True)
            continue

        window_started = time.perf_counter()
        audit_start = len(sample_audit)
        groups = [[code] for code in codes] if args.scheme == 'single' else [codes]
        window_predictions: list[pl.DataFrame] = []
        fitted: list[dict] = []
        with tempfile.TemporaryDirectory(prefix='fixed81-lasso-') as tmp_name:
            temporary = Path(tmp_name)
            for group_index, group in enumerate(groups):
                bounds = {}
                retained = 0
                for code in group:
                    base = stocks[code]
                    train_left, train_right = base.offsets(*train_raw)
                    test_left, test_right = base.offsets(*test_raw)
                    bounds[code] = (train_left, train_right, test_left, test_right)
                    train_count = base.retained(train_left, train_right)
                    test_count = base.retained(test_left, test_right)
                    if train_right - train_left != ntrain or test_right - test_left != ntest:
                        raise ValueError('incomplete compact LASSO grid')
                    sample_audit.extend([
                        {'window': window, 'split': 'train', 'ts_code': code,
                         'grid_rows': ntrain, 'retained': train_count,
                         'excluded': ntrain - train_count},
                        {'window': window, 'split': 'test', 'ts_code': code,
                         'grid_rows': ntest, 'retained': test_count,
                         'excluded': ntest - test_count},
                    ])
                    retained += train_count
                shape = (retained, width)
                train_file = temporary / f'train-{group_index}.bin'
                x = np.memmap(train_file, dtype='float64', mode='w+', shape=shape, order='F')
                y = np.empty(retained, dtype=np.float64)
                offset = 0
                for code in group:
                    base = stocks[code]
                    train_left, train_right, _, _ = bounds[code]
                    values = base.matrix(train_left, train_right)
                    targets = base.targets(train_left, train_right)
                    selected = slice(offset, offset + len(targets))
                    x[selected] = values
                    y[selected] = targets
                    offset += len(targets)
                x.flush()
                if offset != retained or not np.isfinite(y).all():
                    raise ValueError('invalid compact training matrix')
                estimator = Lasso(alpha=float(cfg['lasso_alpha']), tol=float(cfg['lasso_tol']),
                                  max_iter=int(cfg['lasso_max_iter']), copy_X=False,
                                  precompute=args.gram_precompute)
                with warnings.catch_warnings(record=True) as notes:
                    warnings.simplefilter('always')
                    estimator.fit(x, y)
                fitted.append({
                    'stocks': group, 'coef': estimator.coef_.tolist(),
                    'intercept': float(estimator.intercept_), 'n_iter': int(estimator.n_iter_),
                    'dual_gap': float(estimator.dual_gap_),
                    'warnings': [str(note.message) for note in notes],
                })
                del x, y
                train_file.unlink()
                for code in group:
                    base = stocks[code]
                    _, _, test_left, test_right = bounds[code]
                    prediction = estimator.predict(base.matrix(test_left, test_right))
                    if not np.isfinite(prediction).all():
                        raise ValueError('nonfinite LASSO predictions')
                    window_predictions.append(base.selected_keys(test_left, test_right).drop(
                        'sample_eligible').with_columns(
                            pl.Series('prediction_log_rv', prediction),
                            pl.lit(window).alias('window'),
                        ))
        predictions = pl.concat(window_predictions)
        atomic_parquet(predictions, window_root / 'predictions.parquet')
        atomic_json({'models': fitted}, window_root / 'models.json')
        atomic_json(sample_audit[audit_start:], window_root / 'sample_audit.json')
        audit = {
            'window': window, 'train_start': str(calendar[start]),
            'first_test_origin': str(calendar[end]), 'train_rows_per_stock': ntrain,
            'test_rows_per_stock': ntest, 'rows': predictions.height,
            'seconds': time.perf_counter() - window_started,
            'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'output_hashes': {name: file_hash(window_root / name) for name in [
                'predictions.parquet', 'models.json', 'sample_audit.json']},
        }
        atomic_json(audit, complete)
        audits.append(audit)
        all_predictions.append(predictions)
        print(audit, flush=True)

    result = pl.concat(all_predictions).sort(['trade_date', 'ts_code', 'session', 'time_block'])
    if result.unique(['trade_date', 'ts_code', 'session', 'time_block']).height != result.height:
        raise ValueError('duplicate predictions')
    for path, expected in hashes.items():
        if file_hash(Path(path)) != expected:
            raise ValueError(f'input changed during run: {path}')
    atomic_parquet(result, destination / 'predictions.parquet')
    atomic_json(audits, destination / 'window_audit.json')
    atomic_json({'zero_rv_policy': zero_policy,
                 'zero_flag': 'author_ffill_rv_equals_zero_before_clip_v1',
                 'author_deviation': zero_policy != 'retain', 'splits': sample_audit},
                destination / 'sample_audit.json')
    atomic_json({
        'model': 'lasso', 'scheme': args.scheme, 'horizon': horizon,
        'fixed_members': len(codes), 'bounded': bounded, 'rows': result.height,
        'windows': len(audits), 'attempt_seconds': time.perf_counter() - started,
        'total_window_seconds': sum(row['seconds'] for row in audits),
        'peak_rss_bytes': max(row['peak_rss_bytes'] for row in audits),
        'author_parameters': {'alpha': cfg['lasso_alpha'], 'tol': cfg['lasso_tol'],
                              'rolling_days': cfg['lasso_train_days'],
                              'update_days': cfg['lasso_update_days']},
        'preprocessing': 'author full-sample clipping', 'zero_rv_policy': zero_policy,
        'author_deviation': zero_policy != 'retain',
        'feature_execution': 'compact_lag_views_rust_parity_v1',
        'gram_precompute': args.gram_precompute,
        'content_hashes': hashes,
    }, destination / 'manifest.json')
    atomic_json({'status': 'complete', 'identity': identity}, destination / 'run.json')
    print({'rows': result.height, 'seconds': time.perf_counter() - started}, flush=True)


if __name__ == '__main__':
    main()
