import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from correct_fixed81_figure8 import assign_quintiles, joined_oos_losses, quintile_rows, stock_oos_rows


def test_quintiles_are_deterministic_and_cover_81_stocks():
    rows = [{"horizon_minutes": 10, "ts_code": f"S{i:03d}", "n_commonality": 100,
             "adjusted_r_squared": float(i // 2), "commonality_status": "estimated"}
            for i in reversed(range(81))]
    ranked = assign_quintiles(rows)
    counts = {q: sum(row["quintile"] == q for row in ranked) for q in range(1, 6)}
    assert counts == {1: 16, 2: 16, 3: 16, 4: 16, 5: 17}
    assert [row["ts_code"] for row in ranked[:2]] == ["S000", "S001"]


def test_stock_loss_is_observation_weighted_then_stock_equal():
    losses = pl.DataFrame({"ts_code": ["A", "A", "B"], "single": [10., 0., 4.],
                           "universal": [4., 0., 1.], "augmented": [2., 0., 0.]})
    ranked = [
        {"horizon_minutes": 10, "ts_code": "A", "n_commonality": 9,
         "adjusted_r_squared": .1, "commonality_status": "estimated", "commonality_rank": 1, "quintile": 1},
        {"horizon_minutes": 10, "ts_code": "B", "n_commonality": 9,
         "adjusted_r_squared": .2, "commonality_status": "estimated", "commonality_rank": 2, "quintile": 1},
    ]
    stocks = stock_oos_rows(losses, ranked)
    assert np.isclose(stocks[0]["single_minus_universal"], 3.)
    summary = quintile_rows(stocks)[0]
    assert summary["stocks"] == 2 and summary["oos_rows"] == 3
    assert np.isclose(summary["single_minus_universal"], 3.)


def test_joined_oos_accepts_identical_complete_key_sets(tmp_path):
    frame = pl.DataFrame({"trade_date": [date(2020, 1, 1)], "target_trade_date": [date(2020, 1, 2)],
                          "ts_code": ["A"], "session": ["am"], "time_block": [0], "window": [0],
                          "target_log_rv": [1.], "prediction_log_rv": [.9]})
    base = tmp_path / "experiments_fixed81_zero_filtered/horizon=10/model=ols"
    for scheme in ("single", "universal", "augmented"):
        path = base / f"scheme={scheme}" / "predictions.parquet"
        path.parent.mkdir(parents=True)
        frame.write_parquet(path)
    joined, hashes = joined_oos_losses(tmp_path, 10)
    assert joined.height == 1 and len(hashes) == 3
