from datetime import date
import numpy as np
import polars as pl
import pytest
from intraday_volatility.industry_core import nextday_channels,assert_predictions
from intraday_volatility.fixed81_industry import leave_one_out_industry_market


def obs(values):
    return pl.DataFrame({'trade_date':[date(2024,1,2)]*2,'slot':[0,1],'session':['AM','PM'],'time_block':[0,0],'log_rv':values})

def test_two_stock_loo_and_no_self_dependence():
    mapping=pl.DataFrame({'ts_code':['a','b'],'industry':['x','x'],'industry_size':[2,2]})
    frames={'a':obs([2.,5.]),'b':obs([3.,7.])}
    first=leave_one_out_industry_market(frames,mapping)
    np.testing.assert_allclose(first['a']['market_log_rv'],[3.,7.])
    frames['a']=obs([200.,500.])
    second=leave_one_out_industry_market(frames,mapping)
    np.testing.assert_allclose(first['a']['market_log_rv'],second['a']['market_log_rv'])

def test_singleton_errors():
    mapping=pl.DataFrame({'ts_code':['a'],'industry':['x'],'industry_size':[1]})
    with pytest.raises(ValueError,match='no leave-one-out peer'):
        leave_one_out_industry_market({'a':obs([1.,2.])},mapping)

def rows():
    return pl.DataFrame({'trade_date':[date(2024,1,2)],'target_trade_date':[date(2024,1,3)],'ts_code':['a'],'target_daily_log_rv':[1.], 'sample_eligible':[True],'own_d2d_00':[2.],'own_d2d_01':[3.],'market_d2d_00':[4.],'market_d2d_01':[5.]})

def test_nextday_width_order_and_capacity_control():
    f=rows();peer=f.with_columns(pl.lit(6.).alias('market_d2d_00'),pl.lit(7.).alias('market_d2d_01'))
    d,seq,ch=nextday_channels(f,peer,'D');e,_,_=nextday_channels(f,peer,'E')
    assert (seq,ch)==(2,3)
    assert d.select(pl.col('^f_.*$')).row(0)==(2.,4.,6.,3.,5.,7.)
    assert e.select(pl.col('^f_.*$')).row(0)==(2.,4.,4.,3.,5.,5.)
    with pytest.raises(ValueError,match='keys, labels'):
        nextday_channels(f,peer.with_columns(pl.lit(0.).alias('target_daily_log_rv')),'D')

def test_prediction_gate_rejects_missing_duplicates_and_nonfinite():
    f=rows().select('ts_code','trade_date','target_trade_date').with_columns(pl.lit(1.).alias('target_log_rv'),pl.lit(2.).alias('prediction_log_rv'),pl.lit(0).alias('window'))
    assert_predictions([f,f])
    for bad in [pl.concat([f,f]),f.with_columns(pl.lit(float('nan')).alias('prediction_log_rv'))]:
        with pytest.raises(ValueError):assert_predictions([bad])
    with pytest.raises(ValueError):assert_predictions([f,f.with_columns(pl.lit(3.).alias('target_log_rv'))])

def test_block_normalization_matches_legacy_bit_for_bit(tmp_path):
    from intraday_volatility.fixed81_estimators import AuthorNormalization,normalize_float32_blocks
    rng=np.random.default_rng(42);x=rng.normal(size=(91,24));stats=AuthorNormalization(x)
    expected=np.asarray(stats.transform(x),dtype=np.float32)
    np.testing.assert_array_equal(normalize_float32_blocks(x,stats,13),expected)
    memory=np.memmap(tmp_path/'x',dtype='float64',mode='w+',shape=x.shape);memory[:]=x;memory.flush()
    np.testing.assert_array_equal(normalize_float32_blocks(memory,stats,17),expected)
