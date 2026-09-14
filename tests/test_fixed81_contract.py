from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from intraday_volatility.fixed81_contract import fitting_windows, validate_features


def test_full_thousand_days_after_history_and_final_partial_window():
    windows = list(fitting_windows(2101))
    assert windows == [(20,1020,1270),(20,1270,1520),(20,1520,1770),(20,1770,2020),(20,2020,2101)]
    assert (windows[0][1] - windows[0][0]) * 8 == 8000
    assert sum((end-start)*8 - int(end == 2101) for _,start,end in windows) == 8647


def fixture():
    days = [date(2020,1,1)+timedelta(days=i) for i in range(23)]
    ix = np.arange(159,len(days)*8-1)
    frame = pl.DataFrame({"ts_code":["A"]*len(ix),"trade_date":[days[i//8] for i in ix],
        "target_trade_date":[days[(i+1)//8] for i in ix],
        "session":np.where(ix%8<4,"AM","PM"),"time_block":ix%4,
        "target_log_rv":ix.astype(float)+1,"f_0000":ix.astype(float)})
    return days, frame


def test_target_crosses_day_and_lunch_and_rejects_missing_or_misaligned_rows():
    days, frame = fixture()
    validate_features(frame,"A",days,8,["f_0000"])
    with pytest.raises(ValueError): validate_features(frame.slice(1),"A",days,8,["f_0000"])
    with pytest.raises(ValueError): validate_features(frame.reverse(),"A",days,8,["f_0000"])
    with pytest.raises(ValueError): validate_features(frame.with_columns(pl.col("trade_date").alias("target_trade_date")),"A",days,8,["f_0000"])


@pytest.mark.parametrize("bins", [4, 24])
def test_feature_grid_contract_is_frequency_independent(bins):
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(23)]
    ix = np.arange(20 * bins - 1, len(days) * bins - 1)
    frame = pl.DataFrame({"ts_code": ["A"] * len(ix),
        "trade_date": [days[i // bins] for i in ix],
        "target_trade_date": [days[(i + 1) // bins] for i in ix],
        "session": np.where(ix % bins < bins // 2, "AM", "PM"),
        "time_block": ix % (bins // 2), "target_log_rv": ix.astype(float),
        "f_0000": ix.astype(float)})
    validate_features(frame, "A", days, bins, ["f_0000"])
