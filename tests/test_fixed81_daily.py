import polars as pl
import pytest

from intraday_volatility.fixed81_daily import (
    aggregate_daily_intervals,
    align_daily_calendar,
    transform_daily_observations,
)


def _interval_fixture(n_adjacent_returns: int = 239) -> pl.DataFrame:
    rows = []
    for block in range(24):
        count = 9 if block == 0 else 10
        rows.append(
            {
                "trade_date": "2024-01-02",
                "horizon_minutes": 10,
                "rv_1m": 0.01 * (block + 1),
                "rv_positive": 0.005 * (block + 1),
                "rv_negative": 0.005 * (block + 1),
                "sum_r4": 0.0001 * (block + 1),
                "n_adjacent_returns": count,
                # Each interval is complete.  The noon boundary is instead
                # recorded by the daily total of 239 adjacent returns.
                "structural_complete": True,
            }
        )
    rows[-1]["n_adjacent_returns"] += n_adjacent_returns - 239
    return pl.DataFrame(rows)


def test_daily_aggregation_uses_239_adjacent_returns_and_retains_pm_boundary():
    daily = aggregate_daily_intervals(_interval_fixture(), "000001.SZ")
    assert daily["n_adjacent_returns"].to_list() == [239]
    assert daily["structural_complete"].to_list() == [True]
    assert daily["daily_rv"].to_list() == pytest.approx([sum(0.01 * (i + 1) for i in range(24))])
    assert daily["rq"].to_list() == pytest.approx(
        [sum(0.0001 * (i + 1) for i in range(24)) * 239.0 / 3.0]
    )


def test_daily_aggregation_rejects_incomplete_return_grid():
    with pytest.raises(ValueError, match="incomplete daily return grid"):
        aggregate_daily_intervals(_interval_fixture(238), "000001.SZ")


def test_daily_transform_sets_zero_mask_before_full_sample_clip():
    daily = pl.DataFrame(
        {
            "trade_date": ["2024-01-02", "2024-01-03"],
            "ts_code": ["000001.SZ", "000001.SZ"],
            "daily_rv": [0.0, 4.0],
            "rv_positive": [0.0, 2.0],
            "rv_negative": [0.0, 2.0],
            "rq": [0.0, 1.0],
            "n_adjacent_returns": [239, 239],
            "structural_complete": [True, True],
        }
    )
    transformed, bounds = transform_daily_observations(daily, 1e-8, [0.5, 0.5])
    assert bounds == [2.0, 2.0]
    assert transformed["rv_zero_before_clip"].to_list() == [True, False]
    assert transformed["daily_rv"].to_list() == [2.0, 2.0]


def test_calendar_alignment_preserves_missing_day_and_transform_forward_fills():
    daily = pl.DataFrame({
        "trade_date": ["2024-01-02", "2024-01-04"], "ts_code": ["A", "A"],
        "daily_rv": [1., 3.], "rv_positive": [.6, 1.8], "rv_negative": [.4, 1.2],
        "rq": [2., 4.], "n_adjacent_returns": [239, 239], "structural_complete": [True, True],
    }).with_columns(pl.col("trade_date").str.to_date())
    calendar = pl.DataFrame({"trade_date": ["2024-01-02", "2024-01-03", "2024-01-04"]}).with_columns(
        pl.col("trade_date").str.to_date())
    aligned = align_daily_calendar(daily, calendar, "A")
    assert aligned["structural_complete"].to_list() == [True, False, True]
    assert aligned["n_adjacent_returns"].to_list() == [239, 0, 239]
    transformed, _ = transform_daily_observations(aligned, 1e-8, [0., 1.])
    assert transformed["daily_rv"].to_list() == [1., 1., 3.]
    assert transformed["rv_positive"].to_list() == [.6, .6, 1.8]
    assert transformed["rq"].to_list() == [2., 2., 4.]
