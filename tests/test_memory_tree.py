import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_tree_worker_only_changes_pooled_allocation():
    original=Path('src/intraday_volatility/postdefense_train.py').read_text()
    variant=Path('src/intraday_volatility/memory_tree_worker.py').read_text()
    a=original[original.index('def train('):original.index('\n\nif __name__')]
    b=variant[variant.index('def train('):variant.index('\n\nif __name__')]
    start=a.index('            # Reuse the existing appendix-B selector')
    end=a.index('\n        else:',start)
    replacement='''            from .memory_tree import fit_disk_slices
            model, audit = fit_disk_slices(tmp, codes, columns, cfg, 4)
            model.save_model(checkpoint / "model.json")
            stats = None'''
    assert a[:start]+replacement+a[end:]==b


@pytest.mark.parametrize('threads',[1,4])
def test_disk_tree_exact_selection_refit_and_rows(threads,tmp_path):
    code='''
import sys
import numpy as np,polars as pl
from pathlib import Path
from intraday_volatility.memory_tree import fit_disk_slices,pack_slices
assert 'torch' not in sys.modules
sys.path.insert(0,'scripts')
from train_fixed81_xgboost import fit_one
rng=np.random.default_rng(42);cols=[f'f_{i}' for i in range(13)]
frames={}
for split,n in [('train',601),('validation',197)]:
    frames[split]=[]
    for stock in ['a','b']:
        x=rng.normal(size=(n,len(cols)))
        y=.5*x[:,0]+rng.normal(size=n)*.1
        f=pl.DataFrame(x,schema=cols).with_columns(pl.Series('target_log_rv',y))
        f.write_parquet(Path(sys.argv[1])/f'{stock}-{split}.parquet');frames[split].append(f.select(pl.all().cast(pl.Float32)))
cfg=dict(xgb_estimators=80,xgb_max_depth=10,xgb_learning_rate=.1,patience=10,seed=42)
a,aa=fit_one(pl.concat(frames['train']),pl.concat(frames['validation']),cols,cfg,THREADS)
b,bb=fit_disk_slices(Path(sys.argv[1]),['a','b'],cols,cfg,THREADS)
assert aa==bb
assert a.get_booster().save_raw(raw_format='json')==b.get_booster().save_raw(raw_format='json')
x=pl.concat(frames['validation']).select(cols).to_numpy().astype('float32')
np.testing.assert_array_equal(a.predict(x),b.predict(x))
print('exact_disk_tree_parity')
'''.replace('THREADS',str(threads))
    result=subprocess.run([sys.executable,'-c',code,str(tmp_path)],env=dict(os.environ,OPENBLAS_NUM_THREADS='1',POLARS_MAX_THREADS='1',OMP_NUM_THREADS=str(threads)),capture_output=True,text=True,check=True)
    assert 'exact_disk_tree_parity' in result.stdout
