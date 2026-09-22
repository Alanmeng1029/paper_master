import polars as pl
import pytest
from datetime import date

from intraday_volatility.fixed81_industry import (
    eligible_industry_members,
    leave_one_out_industry_market,
)


def test_industry_mapping_excludes_singletons():
    members = pl.DataFrame({"ts_code": ["A", "B", "C"]})
    instruments = pl.DataFrame({"ts_code": ["A", "B", "C"], "industry": ["x", "x", "y"]})
    actual = eligible_industry_members(members, instruments)
    assert actual.select("ts_code", "industry", "industry_size").to_dicts() == [
        {"ts_code": "A", "industry": "x", "industry_size": 2},
        {"ts_code": "B", "industry": "x", "industry_size": 2},
    ]


def test_industry_mapping_rejects_missing_classification():
    members = pl.DataFrame({"ts_code": ["A", "B"]})
    instruments = pl.DataFrame({"ts_code": ["A"], "industry": ["x"]})
    with pytest.raises(ValueError, match="missing industry"):
        eligible_industry_members(members, instruments)


def observation(code, values):
    return pl.DataFrame(
        {
            "trade_date": [date(2024, 1, 2), date(2024, 1, 2)],
            "slot": [0, 1],
            "session": ["AM", "PM"],
            "time_block": [0, 0],
            "log_rv": values,
        }
    )


def test_leave_one_out_industry_mean_excludes_target():
    mapping = pl.DataFrame(
        {"ts_code": ["A", "B", "C"], "industry": ["x", "x", "x"], "industry_size": [3, 3, 3]}
    )
    result = leave_one_out_industry_market(
        {"A": observation("A", [1.0, 2.0]), "B": observation("B", [3.0, 4.0]), "C": observation("C", [5.0, 8.0])},
        mapping,
    )
    assert result["A"]["market_log_rv"].to_list() == [4.0, 6.0]
    assert result["B"]["market_log_rv"].to_list() == [3.0, 5.0]
    assert result["C"]["market_log_rv"].to_list() == [2.0, 3.0]
