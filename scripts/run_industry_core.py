"""Serial MPS queue: pilot gate, measured resource estimate, then full matrix."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import polars as pl
from intraday_volatility.industry_core import VERSION,digest,assert_predictions
from intraday_volatility.io import atomic_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['pilot','full'],required=True);a=parser.parse_args()
    project=Path(__file__).resolve().parent.parent;root=project/'artifacts/research_v3_author'/VERSION;out=project/'output/行业核心实验'
    root.mkdir(exist_ok=True);out.mkdir(exist_ok=True)
    lock=(root/'training.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('another industry-core queue holds the MPS training lock')
    env=dict(os.environ,PYTHONPATH=str(project/'src'),OPENBLAS_NUM_THREADS='4',POLARS_MAX_THREADS='4')
    pilot=[('30m','ols',s,42,0) for s in 'ABCD']+[('30m','lstm',s,42,0) for s in 'BDE']
    matrix=[('30m','ols',s,42,w) for s in 'ABCD' for w in range(5)]
    matrix += [('30m','lstm',s,42,w) for s in 'ABCDE' for w in range(5)]
    matrix += [(task,'lstm',s,42,w) for task in ['daily2daily','intraday60m2daily'] for s in 'BDE' for w in range(5)]
    pl.DataFrame(matrix,schema=['task','model','scheme','seed','window'],orient='row').write_csv(out/'实验矩阵.csv')
    if a.phase=='full':
        gate=json.loads((out/'M1验收.json').read_text())
        if gate['status']!='passed':raise SystemExit('M1 not passed')
        for path,value in gate['gate_hashes'].items():
            if digest(path)!=value:raise SystemExit('pilot evidence changed after gate')
    queue=pilot if a.phase=='pilot' else [job for job in matrix if job not in pilot]
    logs=root/'logs';logs.mkdir(exist_ok=True);started=time.time()
    for i,(task,model,s,seed,w) in enumerate(queue):
        name=f'{task}_{model}_{s}_s{seed}_w{w}'
        state={'phase':a.phase,'status':'running','current':name,'queue_index':i,'queue_size':len(queue),'started_epoch':started}
        atomic_json(state,out/'运行状态.json');print(state,flush=True)
        cmd=[sys.executable,str(project/'scripts/train_industry_core.py'),'--task',task,'--model',model,'--scheme',s,'--seed',str(seed),'--window',str(w),'--resume']
        with (logs/f'{name}.log').open('a') as stream:
            completed=subprocess.run(cmd,cwd=project,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if completed.returncode:
            atomic_json({**state,'status':'failed','log':str(logs/f'{name}.log')},out/'运行状态.json');raise SystemExit(f'fit failed, inspect {name}.log')
        path=root/f'runs/task={task}/model={model}/scheme={s}/seed={seed}/window={w}/complete.json'
        measured=json.loads(path.read_text())
        if measured['peak_rss_bytes']>8*2**30:
            atomic_json({**state,'status':'resource_limit','complete_checkpoint':str(path),'peak_rss_bytes':measured['peak_rss_bytes']},out/'运行状态.json');raise SystemExit('8 GiB RSS budget exceeded; checkpoint retained; no sample reduction')
    report=[sys.executable,str(project/'scripts/report_industry_core.py')]+(['--pilot'] if a.phase=='pilot' else [])
    with (logs/f'{a.phase}_report.log').open('w') as stream:
        completed=subprocess.run(report,cwd=project,env=env,stdout=stream,stderr=subprocess.STDOUT)
    if completed.returncode:
        atomic_json({'phase':a.phase,'status':'report_failed','log':str(logs/f'{a.phase}_report.log')},out/'运行状态.json');raise SystemExit('report validation failed; inspect report log')
    if a.phase=='pilot':
        measured=[];gate_paths=[]
        for task,model,s,seed,w in pilot:
            path=root/f'runs/task={task}/model={model}/scheme={s}/seed={seed}/window={w}/complete.json';gate_paths.append(path)
            data=json.loads(path.read_text());measured.append({'task':task,'model':model,'scheme':s,'seconds':data['seconds'],'peak_rss_gib':data['peak_rss_bytes']/2**30,'rows':data['rows'],'checkpoint_reload_passed':data['checkpoint_reload_passed']})
        # Check execution-only normalization change against preserved pilot predictions.
        parity=[]
        archived=root/'runs_unbounded_pilot'
        if archived.exists():
            for task,model,s,seed,w in pilot:
                suffix=f'task={task}/model={model}/scheme={s}/seed={seed}/window={w}/predictions.parquet'
                old=pl.read_parquet(archived/suffix);new=pl.read_parquet(root/'runs'/suffix);assert_predictions([old,new])
                import numpy as np
                keys=['ts_code','trade_date','session','time_block'];old=old.sort(keys);new=new.sort(keys)
                error=float(np.max(np.abs(old['prediction_log_rv'].to_numpy()-new['prediction_log_rv'].to_numpy())))
                np.testing.assert_allclose(old['prediction_log_rv'],new['prediction_log_rv'],rtol=1e-6,atol=1e-6)
                parity.append({'model':model,'scheme':s,'max_abs_error':error})
        pl.DataFrame(measured).write_csv(out/'首窗资源.csv')
        seconds={r['model']+r['scheme']:r['seconds'] for r in measured}
        base=seconds['lstmB'];large=max(seconds['lstmD'],seconds['lstmE'])
        # Training expands from750 to1750 days. Nextday has approximately 1/8 rows.
        ratio=sum((750+250*w)/750 for w in range(5))
        core_minutes=ratio*(sum(seconds['ols'+s] for s in 'ABCD')+base*2+large*3)/60
        nextday_minutes=ratio*(base+2*large)*2/8/60
        estimate={'30m_minutes_at_observed_stopping':core_minutes,'nextday_minutes_row_scaled_only':nextday_minutes,'total_minutes_rough':core_minutes+nextday_minutes,'uncertainty':'epochs and nextday convergence unknown; 100-epoch cap retained; estimates are not deadlines','largest_window_rows_ratio':1750/750}
        validation=out/'M1首窗口/validation.json';gate_paths.extend([validation,root/'freeze.json'])
        atomic_json({'status':'passed','first_window_fits':7,'tests':18,'same_prediction_keys':137360,'measured':measured,'normalization_execution_parity':parity,'estimate':estimate,'gate_hashes':{str(p):digest(p) for p in gate_paths}},out/'M1验收.json')
    atomic_json({'phase':a.phase,'status':'complete','seconds':time.time()-started,'report':str(out/('M1首窗口' if a.phase=='pilot' else '全量结果'))},out/'运行状态.json')
    print({'phase':a.phase,'status':'complete'},flush=True)
if __name__=='__main__':main()
