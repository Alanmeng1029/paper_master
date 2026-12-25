"""Real-data equivalence probe; does not count as an OOS experiment."""
from pathlib import Path
import json
import sys
import tempfile

import numpy as np
import polars as pl

from intraday_volatility.postdefense import BASE,PROJECT,context,stock_features,digest
from intraday_volatility.fixed81_neural_data import split_for_neural
from intraday_volatility.full_study import training_locks
from intraday_volatility.memory_tree import fit_disk_slices
from intraday_volatility.io import atomic_json

sys.path.insert(0,str(PROJECT/'scripts'))
from train_fixed81_xgboost import fit_one


def main():
    root=BASE/'postdefense_core80_mem_v2'
    out=root/'core_study_v1/proposals';out.mkdir(exist_ok=True)
    records=[]
    with training_locks(),tempfile.TemporaryDirectory() as temporary:
        directory=Path(temporary)
        for horizon,window in [(30,4),(60,0)]:
            job=dict(pool=81,horizon=horizon,model='xgboost',scheme='K',window=window,stages=['P2'])
            frozen,codes,keys,channels,zero=context(root,job)
            calendar=[__import__('datetime').date.fromisoformat(d) for d in frozen['calendar']]
            frames={s:[] for s in ('train','validation')}
            for i,code in enumerate(codes[:2]):
                frame=stock_features(job,code,i,keys,channels,zero)
                parts,_=split_for_neural(frame,calendar,*frozen['windows'][window],240//horizon,250)
                columns=[c for c in frame.columns if c.startswith('f_')]
                for split in frames:
                    part=parts[split].select(columns+['target_log_rv'])
                    part.write_parquet(directory/f'{code}-{split}.parquet')
                    frames[split].append(part.select(pl.all().cast(pl.Float32)))
            a,aa=fit_one(pl.concat(frames['train']),pl.concat(frames['validation']),columns,frozen['config'],4)
            b,bb=fit_disk_slices(directory,codes[:2],columns,frozen['config'],4)
            if aa!=bb:raise ValueError('selection/refit audits differ')
            if a.get_booster().save_raw(raw_format='json')!=b.get_booster().save_raw(raw_format='json'):
                raise ValueError('serialized trees differ')
            values=pl.concat(frames['validation']).select(columns).to_numpy().astype(np.float32)
            np.testing.assert_array_equal(a.predict(values),b.predict(values))
            record=dict(horizon=horizon,window=window,stocks=2,training_rows=sum(f.height for f in frames['train']),
                        validation_rows=len(values),width=len(columns),exact_serialized_model=True,exact_predictions=True,**aa)
            records.append(record);print(json.dumps(record),flush=True)
    sources=[PROJECT/'src/intraday_volatility/memory_tree.py',PROJECT/'src/intraday_volatility/memory_tree_worker.py',Path(__file__).resolve()]
    atomic_json(dict(status='passed',purpose='real-input equivalence; not additional formal OOS cells',cases=records,
                     source_hashes={str(p):digest(p) for p in sources},parent_freeze_hash=digest(root/'freeze.json')),
                out/'tree_equivalence.json')


if __name__=='__main__':main()
