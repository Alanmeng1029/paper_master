from datetime import date, timedelta

import numpy as np
import polars as pl

from scripts.train_fixed81_lasso import CompactStock


def test_compact_stock_matches_interleaved_oldest_first_lags(tmp_path):
    rows = 12
    lag_rows = 4
    own = np.arange(rows, dtype=np.float64) + 0.25
    returns = -np.arange(rows, dtype=np.float64) - 0.5
    zero = np.zeros(rows, dtype=bool)
    zero[5] = True
    path = tmp_path / 'observations.parquet'
    pl.DataFrame({
        'trade_date': [date(2020, 1, 1) + timedelta(days=i // 2) for i in range(rows)],
        'ts_code': ['000001.SZ'] * rows,
        'session': ['am'] * rows,
        'time_block': [i % 2 for i in range(rows)],
        'log_rv': own,
        'return': returns,
        'rv_zero_before_clip': zero,
    }).write_parquet(path)

    compact = CompactStock(path, lag_rows)
    expected = np.stack([
        np.lib.stride_tricks.sliding_window_view(own, lag_rows)[:-1],
        np.lib.stride_tricks.sliding_window_view(returns, lag_rows)[:-1],
    ], axis=2).reshape(rows - lag_rows, 2 * lag_rows)
    np.testing.assert_array_equal(compact.matrix(0, rows - lag_rows, eligible_only=False), expected)
    np.testing.assert_array_equal(compact.target, own[lag_rows:])
    np.testing.assert_array_equal(compact.eligible, (~zero[lag_rows - 1:-1]) & (~zero[lag_rows:]))

    retained = compact.matrix(0, rows - lag_rows)
    np.testing.assert_array_equal(retained, expected[compact.eligible])
    assert compact.selected_keys(0, rows - lag_rows).height == int(compact.eligible.sum())
