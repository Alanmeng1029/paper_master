from datetime import date, datetime, timedelta
import math

import polars as pl

from intraday_volatility.rv import _base, _panel, _returns
from intraday_volatility.research_v2 import _intervals, _returns as v2_returns
from intraday_volatility.features_v2 import _add_exact_slot_lags, _add_target_slot_lags


def bars() -> pl.DataFrame:
    rows = []
    for index in list(range(0, 121)) + list(range(121, 241)):
        timestamp = datetime(2024, 1, 2, 9, 30) + timedelta(minutes=index if index <= 120 else index + 90)
        rows.append(("000001.SZ", timestamp, index, 10.0 + index * .001, 1, 100))
    return pl.DataFrame(rows, schema=["ts_code", "datetime", "minute_index", "close", "volume_share", "amount_cny"], orient="row").with_columns([pl.col("close").alias("open"), pl.col("close").alias("high"), pl.col("close").alias("low")])


def test_no_lunch_or_opening_return():
    result = _returns(bars())
    assert result.filter(pl.col("minute_index").is_in([0, 121]))["log_return"].null_count() == 2
    assert result.filter(pl.col("minute_index") == 122)["log_return"].item() is not None


def test_base_and_panel_require_exact_return_counts():
    base = _base(bars(), date(2024, 1, 2), 1)
    panel = _panel(base, date(2024, 1, 2), 1e-12)
    assert base.filter(pl.col("is_complete_5m")).height == 47
    assert panel.filter(pl.col("is_complete_30m")).height == 7
    assert panel.filter(~pl.col("is_complete_30m")).height == 1


def test_raw_zero_rv_is_not_replaced():
    flat = bars().with_columns(pl.lit(10.0).alias("close"))
    panel = _panel(_base(flat, date(2024, 1, 2), 1), date(2024, 1, 2), 1e-12)
    complete = panel.filter(pl.col("is_complete_30m"))
    assert complete["rv_1m"].max() == 0
    assert complete["log_rv_1m_raw"].null_count() == complete.height
    assert complete["log_rv_1m_floor"].min() == math.log(1e-12)


def test_v2_afternoon_is_clock_anchored_and_first_block_is_incomplete():
    intervals = _intervals(v2_returns(bars()), date(2024, 1, 2), 1e-12)
    pm30 = intervals.filter((pl.col("horizon_minutes") == 30) & (pl.col("session") == "PM"))
    first = pm30.filter(pl.col("time_block") == 0).row(0, named=True)
    second = pm30.filter(pl.col("time_block") == 1).row(0, named=True)
    assert first["first_minute_index"] == 121
    assert first["last_minute_index"] == 150
    assert first["n_adjacent_returns"] == 29
    assert not first["is_complete"]
    assert second["first_minute_index"] == 151
    assert second["last_minute_index"] == 180
    assert second["n_adjacent_returns"] == 30
    assert second["is_complete"]


def test_v2_never_creates_lunch_return():
    returns = v2_returns(bars())
    assert returns.filter(pl.col("minute_index").is_in([0, 121]))["log_return"].null_count() == 2


def test_target_slot_history_uses_forecast_slot_not_current_slot():
    source = pl.DataFrame({
        "ts_code": ["A", "A", "A", "A"], "session": ["AM"] * 4,
        "time_block": [0, 1, 0, 1], "calendar_index": [0, 0, 1, 1],
        "log_rv": [1.0, 10.0, 2.0, 20.0],
    })
    origins = pl.DataFrame({"ts_code": ["A"], "session": ["AM"], "target_block": [1], "calendar_index": [1]})
    result = _add_target_slot_lags(origins, source, max_lag=1)
    assert result["target_slot_lag_1"].item() == 10.0


def test_own_slot_history_uses_observed_rows_even_when_label_row_is_absent():
    observed = pl.DataFrame({"ts_code": ["A", "A"], "session": ["AM", "AM"],
                             "time_block": [0, 0], "calendar_index": [0, 1], "log_rv": [3.0, 4.0]})
    origins = observed.filter(pl.col("calendar_index") == 1)
    result = _add_exact_slot_lags(origins, observed, max_lag=1)
    assert result["own_slot_lag_1"].item() == 3.0
