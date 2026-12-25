"""Identical XGBoost selection/refit with one owned float32 disk matrix."""
from pathlib import Path
import gc
import sys

import numpy as np
import polars as pl

from .postdefense import PROJECT


def pack_slices(paths, columns, target):
    counts=[int(pl.scan_parquet(p).select(pl.len()).collect().item()) for p in paths]
    result=np.memmap(target,mode='w+',dtype=np.float32,shape=(sum(counts),len(columns)))
    labels=np.empty(sum(counts),dtype=np.float32)
    offset=0
    for path,count in zip(paths,counts,strict=True):
        frame=pl.read_parquet(path,columns=columns+['target_log_rv']).select(pl.all().cast(pl.Float32))
        result[offset:offset+count]=frame.select(columns).to_numpy()
        labels[offset:offset+count]=frame['target_log_rv'].to_numpy()
        offset+=count
        del frame
    result.flush()
    return result,labels,counts


def fit_disk_slices(directory,codes,columns,config,threads):
    directory=Path(directory)
    paths=[directory/f'{c}-{s}.parquet' for s in ('train','validation') for c in codes]
    matrix,labels,counts=pack_slices(paths,columns,directory/'tree_float32.bin')
    boundary=sum(counts[:len(codes)])
    sys.path.insert(0,str(PROJECT/'scripts'))
    from train_fixed81_xgboost import new_model
    selector=new_model(config,estimators=int(config['xgb_estimators']),early_stopping=True,threads=threads)
    selector.fit(matrix[:boundary],labels[:boundary],eval_set=[(matrix[boundary:],labels[boundary:])],verbose=False)
    best=int(selector.best_iteration)
    history=[float(v) for v in selector.evals_result()['validation_0']['rmse']]
    selected=best+1
    if not 1<=selected<=int(config['xgb_estimators']):raise ValueError('invalid selected XGBoost tree count')
    del selector
    gc.collect()
    final=new_model(config,estimators=selected,early_stopping=False,threads=threads)
    final.fit(matrix,labels,verbose=False)
    audit=dict(selected_trees=selected,best_iteration_zero_based=best,best_validation_rmse=history[best],
               selection_rounds_run=len(history),validation_rmse_by_round=history,refit_rows=len(labels))
    matrix._mmap.close()
    return final,audit
