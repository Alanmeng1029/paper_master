from datetime import date,timedelta
import numpy as np
import polars as pl
import pytest

from intraday_volatility.fixed81_neural_data import split_for_neural, pack_training_slices
from intraday_volatility.fixed81_estimators import AuthorNormalization


def fixture():
    calendar=[date(2020,1,1)+timedelta(days=i) for i in range(9)]
    return calendar,pl.DataFrame({'trade_date':[calendar[i//2] for i in range(17)],
        'ts_code':['X']*17,'sample_eligible':[i not in (4,11,15) for i in range(17)],
        'f_0000':[100000. if i in (4,11,15) else float(i) for i in range(17)],
        'target_log_rv':[float(i+1) for i in range(17)]})


def test_all_neural_splits_filter_before_training_statistics(tmp_path):
    calendar,frame=fixture()
    parts,audits=split_for_neural(frame,calendar,1,7,9,2,2)
    assert [parts[s].height for s in ('train','validation','test')]==[7,3,2]
    assert [a['excluded'] for a in audits]==[1,1,1]
    assert parts['test']['target_log_rv'].to_list()==[15.,17.]  # No re-pairing across omitted origin.
    path=tmp_path/'stock.parquet'; parts['train'].write_parquet(path)
    x,y=pack_training_slices([path],['f_0000'],tmp_path/'train.bin')
    np.testing.assert_array_equal(y,parts['train']['target_log_rv'].to_numpy())
    stats=AuthorNormalization(x)
    assert stats.mean.item()==np.mean([2,3,5,6,7,8,9])
    assert x.max()<100000  # Excluded origin cannot contaminate mean/variance.


def test_neural_split_requires_full_clock_and_explicit_mask():
    calendar,frame=fixture()
    with pytest.raises(ValueError,match='incomplete'):
        split_for_neural(frame.slice(1).filter(pl.col('f_0000')!=3),calendar,1,7,9,2,2)
    with pytest.raises(ValueError,match='mask'):
        split_for_neural(frame.with_columns(pl.lit(None,dtype=pl.Boolean).alias('sample_eligible')),calendar,1,7,9,2,2)
