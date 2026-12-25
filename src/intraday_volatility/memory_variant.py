"""Explicit allocation-only execution variant for owned experiment inputs.

The original model/optimizer/split workers remain byte-for-byte unchanged.
Owned raw memmaps are consumed after their statistics have been fitted.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np

from .postdefense import PROJECT,digest,job_name,read_freeze
from .io import atomic_json


def normalize_owned_memmap(values,stats,block_rows):
    if block_rows<1:raise ValueError('positive normalization block size required')
    if not isinstance(values,np.memmap) or not values.flags.c_contiguous:
        result=np.empty(values.shape,dtype=np.float32)
        for i in range(0,len(values),block_rows):result[i:i+block_rows]=np.asarray(stats.transform(values[i:i+block_rows]),dtype=np.float32)
        return result
    shape=values.shape;dtype=values.dtype;filename=values.filename;base_offset=values.offset
    if len(shape)!=2:raise ValueError('owned experiment mapping must be a flat row matrix')
    # The worker owns this mapping; after this function it uses only its shape,
    # normalized data, and fitted moments. No live tensor aliases the raw file.
    values.flush();values._mmap.close()
    result=np.empty(shape,dtype=np.float32)
    for i in range(0,shape[0],block_rows):
        block=np.memmap(filename,mode='r',dtype=dtype,shape=(min(block_rows,shape[0]-i),shape[1]),
                        offset=base_offset+i*shape[1]*dtype.itemsize)
        result[i:i+block_rows]=np.asarray(stats.transform(block),dtype=np.float32)
        block._mmap.close()
    return result


def fit_tree_releasing_selection(train,validation,columns,config,threads):
    sys.path.insert(0,str(PROJECT/'scripts'))
    from train_fixed81_xgboost import new_model
    train_x=np.asarray(train.select(columns).to_numpy(),dtype=np.float32)
    train_y=np.asarray(train['target_log_rv'].to_numpy(),dtype=np.float32)
    valid_x=np.asarray(validation.select(columns).to_numpy(),dtype=np.float32)
    valid_y=np.asarray(validation['target_log_rv'].to_numpy(),dtype=np.float32)
    selector=new_model(config,estimators=int(config['xgb_estimators']),early_stopping=True,threads=threads)
    selector.fit(train_x,train_y,eval_set=[(valid_x,valid_y)],verbose=False)
    best=int(selector.best_iteration)
    history=[float(v) for v in selector.evals_result()['validation_0']['rmse']]
    selected=best+1
    if not 1<=selected<=int(config['xgb_estimators']):raise ValueError('invalid selected XGBoost tree count')
    del selector;gc.collect()
    combined_x=np.concatenate((train_x,valid_x),axis=0);combined_y=np.concatenate((train_y,valid_y),axis=0)
    del train_x,valid_x,train_y,valid_y;gc.collect()
    final=new_model(config,estimators=selected,early_stopping=False,threads=threads)
    final.fit(combined_x,combined_y,verbose=False)
    return final,dict(selected_trees=selected,best_iteration_zero_based=best,best_validation_rmse=history[best],
                     selection_rounds_run=len(history),validation_rmse_by_round=history,refit_rows=int(combined_x.shape[0]))


def train(root,job,resume=False):
    root=Path(root);frozen=read_freeze(root)
    variant=frozen.get('execution_variant',{})
    if variant.get('name')!='owned_mapping_mem_v2':raise ValueError('memory worker requires explicit variant freeze')
    if job['model'] in ('lstm','attention'):
        from . import fixed81_estimators as estimators
        estimators.normalize_float32_blocks=normalize_owned_memmap
    elif job['model']=='xgboost':
        # Keep PyTorch completely absent from this native tree process.
        sys.path.insert(0,str(PROJECT/'scripts'))
        import train_fixed81_xgboost as tree
        tree.fit_one=fit_tree_releasing_selection
    from .postdefense_train import train as original_train
    original_train(root,job,resume)
    directory=root/'runs'/job_name(job);marker=directory/'complete.json'
    metadata=json.loads(marker.read_text())
    atomic_json(dict(variant=variant['name'],source_hash=digest(Path(__file__)),
        allocation_changes='owned memmap block remapping; release tree selector and redundant arrays before refit',
        unchanged='features, moments arithmetic, seed, batch order, optimizer, model, stopping and budgets'),directory/'memory_runtime.json')
    metadata['hashes']['memory_runtime.json']=digest(directory/'memory_runtime.json')
    metadata['execution_variant']=variant['name'];atomic_json(metadata,marker)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--job',required=True);p.add_argument('--resume',action='store_true')
    a=p.parse_args();train(a.root,json.loads(a.job),a.resume)
