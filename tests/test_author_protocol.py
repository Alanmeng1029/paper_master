import numpy as np

from intraday_volatility.author_protocol import author_transform, bins_per_day, har_windows, reference_features, windows


def test_author_transform_forward_fills_before_full_sample_clip():
    values = np.array([np.nan, 1.0, np.nan, 100.0, 2.0])
    got, bounds = author_transform(values, clip=True, quantiles=(0.0, 0.5))
    assert np.isnan(got[0])
    assert got.tolist()[1:] == [1.0, 1.0, 1.5, 1.5]
    assert bounds == [1.0, 1.5]


def test_author_intraday_lags_are_continuous_20_day_bins_and_channel_interleaved():
    own = np.arange(480, dtype=float)
    market = own + 1000
    returns = own + 2000
    x = reference_features(own, market, returns, 10, "ols", augmented=True)
    assert x.shape == (480, 960)
    assert x[-1, :4].tolist() == [0.0, 1000.0, 1.0, 1001.0]
    assert x[-1, -2:].tolist() == [479.0, 1479.0]


def test_author_har_a_share_windows_and_no_current_market_term():
    assert bins_per_day(10) == 24
    assert har_windows(10) == [3, 6, 12, 24, 120, 480]
    own = np.arange(500, dtype=float)
    market = own + 1000
    x = reference_features(own, market, own, 10, "har", augmented=True)
    # current own, six own rolling means, own diurnal, then six market means and market diurnal.
    assert x.shape[1] == 15
    assert x[-1, 0] == 499
    assert x[-1, 8] == np.mean(market[-3:])


def test_window_protocol_expands_except_lasso():
    cfg = {"initial_train_days": 1000, "update_days": 250, "validation_days": 250,
           "lasso_train_days": 800, "lasso_update_days": 60}
    assert next(windows(1300, cfg, "har")) == {"train_start": 0, "train_end": 1000, "valid_end": 1000, "test_start": 1000, "test_end": 1250}
    assert next(windows(1001, cfg, "lasso")) == {"train_start": 200, "train_end": 1000, "valid_end": 1000, "test_start": 1000, "test_end": 1001}
