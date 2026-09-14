import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_fixed81_daily_intraday_commonality import comparison_summary, moving_block_mean_ci


def test_block_bootstrap_is_deterministic():
    values = np.arange(24., dtype=float)
    assert moving_block_mean_ci(values) == moving_block_mean_ci(values)


def test_comparison_uses_only_common_months_and_paired_differences():
    rows = []
    for month in range(12):
        rows.append({"frequency": "daily", "period": f"M{month:02d}", "stock_equal_adjusted_r_squared": .2})
        rows.append({"frequency": "10m", "period": f"M{month:02d}", "stock_equal_adjusted_r_squared": .3})
    rows.append({"frequency": "10m", "period": "extra", "stock_equal_adjusted_r_squared": .9})
    summary = comparison_summary(pl.DataFrame(rows))
    daily = next(row for row in summary if row["frequency"] == "daily")
    intraday = next(row for row in summary if row["frequency"] == "10m")
    assert daily["common_months"] == 12 and np.isclose(daily["mean_difference_vs_daily"], 0.)
    assert intraday["common_months"] == 12 and np.isclose(intraday["mean_difference_vs_daily"], .1)
