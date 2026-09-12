"""Bounded real-data parity against the author's actual preprocess class.

Runs an independent, in-memory sklearn fit; never used for production features.
"""
import argparse
import ast
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import Lasso
import yaml

p=argparse.ArgumentParser()
p.add_argument('run',type=Path)
p.add_argument('--config',type=Path,default=Path('configs/author_v3.yaml'))
p.add_argument('--window',type=int,default=0)
p.add_argument('--stock',help='One Single stock for a bounded diagnostic inside a full run')
a=p.parse_args()
cfg=yaml.safe_load(a.config.read_text())
manifest=json.loads((a.run/'manifest.json').read_text())
if not a.stock and (not manifest['bounded'] or manifest['fixed_members']>10 or manifest['windows']!=1):
    raise ValueError('oracle is bounded to at most 10 stocks and one window')
if a.stock and manifest['scheme']!='single': raise ValueError('stock diagnostic requires Single')
root=Path(cfg['artifact_root'])
obs=root/cfg['fixed_observation_directory']/'horizon=30'
source=Path('IntradayVoltility/hf_lasso.py')
tree=ast.parse(source.read_text())
definition=[node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='preprocess']
assert len(definition)==1
module=compile(ast.Module(body=definition,type_ignores=[]),str(source),'exec')
window_root=a.run/f'window={a.window}'
audit=json.loads((window_root/'complete.json').read_text())
models=json.loads((window_root/'models.json').read_text())['models']
if a.stock:
    models=[m for m in models if m['stocks']==[a.stock]]
    if len(models)!=1: raise ValueError('requested stock not found')
predictions=pl.read_parquet(window_root/'predictions.parquet')
max_coef=max_pred=0.0
for model in models:
    train_x=[]; train_y=[]; test_x=[]; actual=[]
    for code in model['stocks']:
        frame=pl.read_parquet(obs/f'stock={code}/observations.parquet')
        index=pd.Index(np.arange(frame.height))
        data=pd.DataFrame({'rv':frame['log_rv'].to_numpy(),'ret':frame['return'].to_numpy()},index=index)
        env={'np':np,'pd':pd,'data':data}
        exec(module,env)
        prepared=env['preprocess']([data['rv'],data['ret']],data['rv'],back_day=list(range(160)))
        origin=np.asarray(prepared.idx,dtype=int)
        dates=np.asarray(frame['trade_date'].to_list(),dtype='datetime64[D]')[origin]
        zeros=frame['rv_zero_before_clip'].to_numpy()
        eligible=~zeros[origin] & ~zeros[origin+1]
        start=np.datetime64(audit['train_start']); end=np.datetime64(audit['first_test_origin'])
        calendar=frame['trade_date'].unique(maintain_order=True).to_list()
        stop=calendar.index(pd.Timestamp(end).date())+60
        finish=np.datetime64(calendar[stop]) if stop<len(calendar) else np.datetime64(calendar[-1])+np.timedelta64(1,'D')
        tr=(dates>=start)&(dates<end)&eligible
        te=(dates>=end)&(dates<finish)&eligible
        x=prepared.x.reshape(len(origin),-1)
        train_x.append(x[tr]); train_y.append(prepared.y[tr].reshape(-1))
        test_x.append(x[te])
        actual.append(predictions.filter(pl.col('ts_code')==code).sort(['trade_date','session','time_block'])['prediction_log_rv'].to_numpy())
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter('always')
        reference=Lasso(alpha=1e-4,tol=1e-3).fit(np.concatenate(train_x),np.concatenate(train_y))
    coef_diff=float(np.max(np.abs(reference.coef_-np.array(model['coef']))))
    pred=reference.predict(np.concatenate(test_x)); stored=np.concatenate(actual)
    np.testing.assert_allclose(reference.coef_,model['coef'],rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(pred,stored,rtol=1e-10,atol=1e-10)
    assert reference.n_iter_==model['n_iter']
    assert [str(n.message) for n in notes]==model['warnings']
    max_coef=max(max_coef,coef_diff); max_pred=max(max_pred,float(np.max(np.abs(pred-stored))))
report={'author_actual_preprocess':True,'stocks':sum(len(m['stocks']) for m in models),'window':a.window,
        'max_abs_coefficient_difference':max_coef,'max_abs_prediction_difference':max_pred,
        'same_iterations_and_warnings':True}
name=f'author_oracle_window{a.window}_{a.stock}.json' if a.stock else 'author_oracle_validation.json'
(a.run/name).write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
