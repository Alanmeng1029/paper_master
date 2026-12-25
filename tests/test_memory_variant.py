import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from intraday_volatility.memory_variant import normalize_owned_memmap
from intraday_volatility.fixed81_estimators import AuthorNormalization


@pytest.mark.parametrize('offset,block_rows',[(0,8192),(128,63)])
def test_owned_remapping_is_bitwise_equal_and_handles_unaligned_rows(tmp_path,offset,block_rows):
    source=np.random.default_rng(42).normal(size=(10001,13))
    mapped=np.memmap(tmp_path/'input.bin',mode='w+',dtype=np.float64,shape=source.shape,offset=offset)
    mapped[:]=source;mapped.flush()
    stats=AuthorNormalization(mapped)
    expected=np.asarray(stats.transform(source),dtype=np.float32)
    actual=normalize_owned_memmap(mapped,stats,block_rows)
    np.testing.assert_array_equal(actual,expected)
    assert mapped._mmap.closed


def test_non_owned_array_remains_accessible():
    values=np.random.default_rng(42).normal(size=(101,9));before=values.copy();stats=AuthorNormalization(values)
    np.testing.assert_array_equal(normalize_owned_memmap(values,stats,13),np.asarray(stats.transform(values),dtype=np.float32))
    np.testing.assert_array_equal(values,before)


@pytest.mark.parametrize('threads',[1,4])
def test_tree_variant_keeps_native_runtime_isolated_and_exact_predictions(threads):
    code='''
import sys
import numpy as np, polars as pl
from intraday_volatility.memory_variant import fit_tree_releasing_selection
assert 'torch' not in sys.modules
sys.path.insert(0,'scripts')
from train_fixed81_xgboost import fit_one
rng=np.random.default_rng(42);x=rng.normal(size=(1800,8)).astype('float32');y=(.4*x[:,0]+.2*x[:,1]+rng.normal(size=1800)*.05).astype('float32')
cols=[f'f_{i}' for i in range(8)]
frame=pl.DataFrame(x,schema=cols).with_columns(pl.Series('target_log_rv',y))
cfg=dict(xgb_estimators=80,xgb_max_depth=10,xgb_learning_rate=.1,patience=10,seed=42)
a,aa=fit_one(frame[:1400],frame[1400:],cols,cfg,1)
b,bb=fit_tree_releasing_selection(frame[:1400],frame[1400:],cols,cfg,1)
assert aa==bb
np.testing.assert_array_equal(a.predict(x),b.predict(x))
assert a.get_booster().save_raw(raw_format='json')==b.get_booster().save_raw(raw_format='json')
print('exact_tree_parity')
'''
    code=code.replace('cols,cfg,1)',f'cols,cfg,{threads})')
    result=subprocess.run([sys.executable,'-c',code],env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS=str(threads)),capture_output=True,text=True,check=True)
    assert 'exact_tree_parity' in result.stdout
