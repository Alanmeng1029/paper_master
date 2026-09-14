import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_fixed81_daily_commonality import monthly_rows, paper_daily_frame, regression_rows


def test_daily_market_is_arithmetic_mean_in_rv_levels():
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(4)]
    x = np.arange(1., 5.)
    frames = [pl.DataFrame({"trade_date": dates, "ts_code": [code] * 4, "daily_rv": scale * x})
              for code, scale in (("A", .5), ("B", 1.), ("C", 1.5))]
    frame = paper_daily_frame(frames)
    expected = np.tile(x, 3)
    np.testing.assert_allclose(frame.sort(["ts_code", "trade_date"])["market_daily_rv"], expected)
    rows = regression_rows(frame)
    full = [row for row in rows if row["aggregation"] == "full_sample"]
    assert len(full) == 3 and all(np.isclose(row["adjusted_r_squared"], 1.) for row in full)
    monthly = monthly_rows(rows)
    assert len(monthly) == 1 and np.isclose(monthly[0]["stock_equal_adjusted_r_squared"], 1.)
