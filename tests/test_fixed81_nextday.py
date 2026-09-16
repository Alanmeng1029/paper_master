from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from intraday_volatility.fixed81_nextday import (
    build_nextday_rows,
    har_feature_frame,
    lstm_sequence_columns,
    nextday_fitting_windows,
    nextday_lasso_windows,
    predictor_columns,
)
from intraday_volatility.fixed81_nextday_robust import robust_feature_frame


def _daily_fixture(days: int = 23):
    dates = [date(2024, 1, 1) + timedelta(days=index) for index in range(days)]
    daily = pl.DataFrame(
        {
            "trade_date": dates,
            "ts_code": ["000001.SZ"] * days,
            "daily_log_rv": [float(index) for index in range(days)],
            "rv_zero_before_clip": [False] * days,
        }
    )
    market = pl.DataFrame(
        {"trade_date": dates, "market_daily_log_rv": [100.0 + index for index in range(days)]}
    )
    return dates, daily, market


def _intraday_fixture(dates, bins: int, value: str):
    return pl.DataFrame(
        {
            "trade_date": [day for day in dates for _ in range(bins)],
            "slot": [slot for _ in dates for slot in range(bins)],
            value: [float(day_index * 10 + slot) for day_index in range(len(dates)) for slot in range(bins)],
        }
    )


def test_daily2daily_rows_use_current_day_and_next_complete_day_target():
    dates, daily, market = _daily_fixture()
    rows = build_nextday_rows(daily, market)
    assert rows.height == 3
    first = rows.row(0, named=True)
    assert first["trade_date"] == dates[19]
    assert first["target_trade_date"] == dates[20]
    assert first["own_d2d_00"] == 0.0
    assert first["own_d2d_19"] == 19.0
    assert first["target_daily_log_rv"] == 20.0
    assert predictor_columns(rows, "single") == [f"own_d2d_{index:02d}" for index in range(20)]
    assert len(predictor_columns(rows, "augmented")) == 40


def test_intraday2daily_replaces_only_current_daily_value_and_keeps_intraday_zero():
    dates, daily, market = _daily_fixture()
    own_intra = _intraday_fixture(dates, 8, "log_rv")
    own_intra = own_intra.with_columns(
        pl.when((pl.col("trade_date") == dates[19]) & (pl.col("slot") == 0))
        .then(0.0)
        .otherwise(pl.col("log_rv"))
        .alias("log_rv")
    )
    market_intra = _intraday_fixture(dates, 8, "market_log_rv")
    rows = build_nextday_rows(
        daily, market, intraday=own_intra, market_intraday=market_intra, horizon=30
    )
    first = rows.row(0, named=True)
    assert [first[f"own_i2d_{index:02d}"] for index in range(19)] == [float(index) for index in range(19)]
    assert [first[f"own_i2d_{index:02d}"] for index in range(19, 27)] == [0.0] + [190.0 + index for index in range(1, 8)]
    # Intraday values are not part of zero eligibility.
    assert first["sample_eligible"] is True


def test_intraday2daily_rejects_missing_slot_before_training():
    dates, daily, market = _daily_fixture()
    own_intra = _intraday_fixture(dates, 8, "log_rv").slice(0, 8 * len(dates) - 1)
    market_intra = _intraday_fixture(dates, 8, "market_log_rv")
    with pytest.raises(ValueError, match="stock intraday grid"):
        build_nextday_rows(daily, market, intraday=own_intra, market_intraday=market_intra, horizon=30)


def test_lstm_ablation_drops_matched_own_and_market_time_position():
    dates, daily, market = _daily_fixture()
    rows = build_nextday_rows(
        daily, market, intraday=_intraday_fixture(dates, 4, "log_rv"),
        market_intraday=_intraday_fixture(dates, 4, "market_log_rv"), horizon=60,
    )
    columns, sequence_length, channels = lstm_sequence_columns(rows, "augmented", (19,))
    assert sequence_length == 22
    assert channels == 2
    assert "own_i2d_19" not in columns
    assert "market_i2d_19" not in columns
    assert columns[-2:] == ["own_i2d_22", "market_i2d_22"]
    assert all(columns[index].split("_i2d_")[1] == columns[index + 1].split("_i2d_")[1]
               for index in range(0, len(columns), 2))


def test_nextday_windows_embargo_origin_whose_label_is_first_test_day():
    window = next(nextday_fitting_windows(1300, initial=1000, step=250, warmup=20))
    assert window == {
        "train_start": 19,
        "train_end": 1019,
        "validation_start": 1019,
        "validation_end": 1019,
        "embargo_origin": 1019,
        "test_start": 1020,
        "test_end": 1270,
    }
    assert window["train_end"] - window["train_start"] == 1000


def test_nextday_lasso_uses_rolling_800_days_and_60_day_updates():
    windows = list(nextday_lasso_windows(1300, initial=1000, step=60, warmup=20, train_days=800))
    assert windows[0] == {
        "train_start": 219,
        "train_end": 1019,
        "validation_start": 1019,
        "validation_end": 1019,
        "embargo_origin": 1019,
        "test_start": 1020,
        "test_end": 1080,
    }
    assert windows[1]["train_start"] == 279
    assert windows[1]["test_start"] == 1080
    assert all(window["train_end"] - window["train_start"] == 800 for window in windows)


def test_har_features_follow_daily_and_intraday_replacement_contracts():
    _, daily, market = _daily_fixture()
    daily_rows = build_nextday_rows(daily, market)
    daily_har, daily_columns = har_feature_frame(daily_rows, "augmented")
    first = daily_har.row(0, named=True)
    assert daily_columns == ["har_own_current", "har_own_mean_2", "har_own_mean_5",
                             "har_own_mean_10", "har_own_mean_20", "har_market_mean_2",
                             "har_market_mean_5", "har_market_mean_10", "har_market_mean_20"]
    assert first["har_own_current"] == 19.0
    assert first["har_own_mean_2"] == 18.5
    assert first["har_own_mean_20"] == 9.5
    dates = daily["trade_date"].to_list()
    intraday_rows = build_nextday_rows(
        daily, market, intraday=_intraday_fixture(dates, 8, "log_rv"),
        market_intraday=_intraday_fixture(dates, 8, "market_log_rv"), horizon=30)
    intraday_har, columns = har_feature_frame(intraday_rows, "single")
    first = intraday_har.row(0, named=True)
    assert columns[:8] == [f"har_own_intraday_{slot:02d}" for slot in range(8)]
    assert columns[-4:] == ["har_own_prior_mean_2", "har_own_prior_mean_5",
                            "har_own_prior_mean_10", "har_own_prior_mean_19"]
    assert first["har_own_intraday_00"] == 190.0
    assert first["har_own_prior_mean_2"] == 17.5


def test_shar_and_harq_features_follow_paper_robustness_equations():
    dates, daily, market = _daily_fixture()
    daily = daily.with_columns(
        pl.Series("rv_positive", [float(index + 1) for index in range(len(dates))]),
        pl.Series("rv_negative", [float(index + 2) for index in range(len(dates))]),
        pl.Series("rq", [float((index + 1) ** 2) for index in range(len(dates))]),
    )
    base = build_nextday_rows(daily, market)
    shar, shar_columns = robust_feature_frame(
        base, daily, model="shar", scheme="single", epsilon=1e-16, quantiles=[0.0, 1.0]
    )
    first = shar.row(0, named=True)
    assert shar_columns == ["shar_own_positive_current", "shar_own_negative_current",
                            "shar_own_mean_5", "shar_own_mean_20"]
    assert first["shar_own_positive_current"] == pytest.approx(np.log(20.0))
    assert first["shar_own_negative_current"] == pytest.approx(np.log(21.0))
    assert first["shar_own_mean_5"] == pytest.approx(17.0)
    harq, harq_columns = robust_feature_frame(
        base, daily, model="harq", scheme="augmented", epsilon=1e-16, quantiles=[0.0, 1.0]
    )
    first = harq.row(0, named=True)
    assert harq_columns[:4] == ["harq_own_current", "harq_own_rq_interaction",
                                "harq_own_mean_5", "harq_own_mean_20"]
    assert first["harq_own_current"] == 19.0
    assert first["harq_own_rq_interaction"] == pytest.approx(19.0 * 20.0)
    assert harq_columns[-4:] == ["har_market_mean_2", "har_market_mean_5",
                                 "har_market_mean_10", "har_market_mean_20"]


def test_intraday_harq_pairs_each_rv_slot_with_its_rq_and_keeps_prior_daily_means():
    dates, daily, market = _daily_fixture()
    daily = daily.with_columns(
        pl.lit(1.0).alias("rv_positive"), pl.lit(1.0).alias("rv_negative"), pl.lit(1.0).alias("rq")
    )
    base = build_nextday_rows(
        daily, market, intraday=_intraday_fixture(dates, 8, "log_rv"),
        market_intraday=_intraday_fixture(dates, 8, "market_log_rv"), horizon=30,
    )
    components = _intraday_fixture(dates, 8, "robust_rq").with_columns(
        pl.lit(4.0).alias("robust_rq"), pl.lit(0.5).alias("robust_rv_positive"),
        pl.lit(0.25).alias("robust_rv_negative"),
    )
    frame, columns = robust_feature_frame(
        base, daily, model="harq", scheme="single", epsilon=1e-16,
        quantiles=[0.0, 1.0], intraday_components=components,
    )
    first = frame.row(0, named=True)
    assert len(columns) == 18
    assert first["harq_own_intraday_00"] == 190.0
    assert first["harq_own_rq_interaction_00"] == 380.0
    assert first["harq_own_prior_mean_5"] == 16.0
    assert first["harq_own_prior_mean_19"] == 9.0
