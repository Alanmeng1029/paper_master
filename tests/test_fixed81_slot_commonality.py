import sys
from pathlib import Path
import numpy as np
import polars as pl
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from correct_fixed81_slot_commonality import estimate, summarize


def test_stockwise_regression_does_not_collapse_opposing_loadings():
    x=np.arange(1.,7.)
    frame=pl.DataFrame({'ts_code':['A']*6+['B']*6,'slot':[0]*12,
        'log_rv':np.r_[x,-x], 'market_log_rv':np.r_[x,x], 'rv_zero_before_clip':[False]*12})
    rows=estimate(frame,30)
    assert len(rows)==2
    summary=summarize(rows)[0]
    assert summary['estimated_stocks']==2
    assert np.isclose(summary['mean_adjusted_r_squared'],1.)
    assert np.isclose(summary['std_across_stocks'],0.)
    # Pooled fit would lose the perfect within-stock relationships.
    assert np.isclose(np.corrcoef(frame['log_rv'],frame['market_log_rv'])[0,1],0.)


def test_origin_filter_and_constant_stocks_are_explicit():
    frame=pl.DataFrame({'ts_code':['A']*4+['B']*4,'slot':[1]*8,
        'log_rv':[1.,2.,3.,4.,5.,5.,5.,5.], 'market_log_rv':[1.,2.,3.,4.]*2,
        'rv_zero_before_clip':[True,False,False,False]*2})
    rows=estimate(frame,60,True)
    assert all(r['n']==3 for r in rows)
    assert rows[1]['status']=='constant_stock'
    s=summarize(rows)[0]
    assert s['stocks']==2 and s['estimated_stocks']==1 and s['std_across_stocks'] is None
