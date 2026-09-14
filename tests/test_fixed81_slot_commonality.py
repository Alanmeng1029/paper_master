import sys
from pathlib import Path
import numpy as np
import polars as pl
from datetime import date, timedelta
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from correct_fixed81_slot_commonality import estimate, summarize


def test_stockwise_regression_does_not_collapse_opposing_loadings():
    x=np.arange(1.,7.)
    dates=[date(2020,1,1)+timedelta(days=i) for i in range(6)]
    levels=np.r_[.5*x,x,1.5*x]
    frame=pl.DataFrame({'trade_date':dates*3,'ts_code':['A']*6+['B']*6+['C']*6,'slot':[0]*18,
        'log_rv':np.log(levels), 'market_log_rv':np.zeros(18), 'rv_zero_before_clip':[False]*18})
    rows=estimate(frame,30)
    assert len(rows)==3
    summary=summarize(rows)[0]
    assert summary['estimated_stocks']==3
    assert np.isclose(summary['mean_adjusted_r_squared'],1.)
    assert np.isclose(summary['std_across_stocks'],0.)


def test_origin_filter_and_constant_stocks_are_explicit():
    dates=[date(2020,1,1)+timedelta(days=i) for i in range(4)]
    frame=pl.DataFrame({'trade_date':dates*2,'ts_code':['A']*4+['B']*4,'slot':[1]*8,
        'log_rv':np.log([1.,2.,3.,4.,5.,5.,5.,5.]), 'market_log_rv':[1.,2.,3.,4.]*2,
        'rv_zero_before_clip':[True,False,False,False]*2})
    rows=estimate(frame,60,True)
    assert all(r['n']==3 for r in rows)
    assert rows[1]['status']=='constant_stock'
    s=summarize(rows)[0]
    assert s['stocks']==2 and s['estimated_stocks']==1 and s['std_across_stocks'] is None
