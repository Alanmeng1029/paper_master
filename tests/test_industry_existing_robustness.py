"""Scientific gates for the existing-prediction robustness report."""
from datetime import date
from pathlib import Path
import sys

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_industry_existing_robustness import (
    bootstrap_statistics, checked_predictions, holm_adjust, loss_matrices,
)


def fixture_predictions():
    return pl.DataFrame({
        "ts_code": ["A", "B"], "trade_date": [date(2024, 1, 2)] * 2,
        "target_trade_date": [date(2024, 1, 3)] * 2, "window": [0, 0],
        "target_log_rv": [0., np.log(2.)], "prediction_log_rv": [0., 0.],
    })


def test_independent_loss_has_known_level_ratio_value():
    result = checked_predictions(fixture_predictions())
    np.testing.assert_allclose(result["qlike"], [0., 1. - np.log(2.)], atol=1e-15)
    np.testing.assert_allclose(result["log_mse"], [0., np.log(2.) ** 2], atol=1e-15)


def test_bad_predictions_fail_without_silent_intersection_or_dropping():
    frame = fixture_predictions()
    for bad in [frame.head(1), pl.concat([frame, frame.head(1)]),
                frame.with_columns(pl.lit(None).cast(pl.String).alias("ts_code")),
                frame.with_columns(pl.lit(np.nan).alias("prediction_log_rv")),
                frame.with_columns(pl.lit(1.).alias("target_log_rv"))]:
        with pytest.raises(ValueError):
            checked_predictions(bad, frame)


def test_stock_equal_bootstrap_recounts_rows_instead_of_equal_day_means():
    # Stock A: date 1 has two records totaling 6; date 2 has one record of 9.
    # Stock B: one record per date, totaling 4 and 8. Full statistic is (5+6)/2.
    frame = pl.DataFrame({"trade_date": [date(2024, 1, 2)] * 3 + [date(2024, 1, 3)] * 2,
                          "ts_code": ["A", "A", "B", "A", "B"], "loss": [2., 4., 4., 9., 8.]})
    _, stocks, counts, values = loss_matrices(frame, ["loss"])
    assert stocks == ["A", "B"]
    point_stock, draws = bootstrap_statistics(values["loss"], counts, np.array([[1., 1.], [2., 0.], [0., 2.]]))
    np.testing.assert_allclose(point_stock, [5., 6.])
    np.testing.assert_allclose(draws.mean(axis=1), [5.5, 3.5, 8.5])
    assert point_stock.mean() != (3.5 + 8.5) / 2


def test_bootstrap_empty_stock_is_error():
    with pytest.raises(ValueError, match="no resampled records"):
        bootstrap_statistics(np.array([[1., 0.], [0., 2.]]), np.eye(2), np.array([[2., 0.]]))


def test_holm_monotone_and_returns_original_order():
    rows = [{"p_raw": .04}, {"p_raw": .01}, {"p_raw": .02}, {"p_raw": .7}]
    holm_adjust(rows)
    np.testing.assert_allclose([r["p_holm"] for r in rows], [.08, .04, .06, .7])
