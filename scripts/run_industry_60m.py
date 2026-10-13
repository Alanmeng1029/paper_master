"""Serial pilot/full queue with technical gates and measured resource budget."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import polars as pl
from intraday_volatility.industry_core import assert_predictions,digest
from intraday_volatility.io import atomic_json
from report_industry_existing_robustness import checked_predictions

VERSION='industry_core_60m_frozen_v1'
MATRIX=[('ols',s,w) for s in 'ABCD' for w in range(5)]+[('lstm',s,w) for s in 'ABCDE' for w in range(5)]
PILOT=[('ols',s,0) for s in 'ABCD']+[('lstm',s,0) for s in 'BDE']

def window_path(root,model,scheme,w):
    return root/f'runs/task=60m/model={model}/scheme={scheme}/seed=42/window={w}'

def gate(root,tasks):
    frames=[];measurements=[]
    for model,scheme,w in tasks:
        wr=window_path(root,model,scheme,w);m=json.loads((wr/'complete.json').read_text())
        if not m['checkpoint_reload_passed']:raise ValueError('checkpoint reload failed')
        for name,value in m['output_hashes'].items():
            if digest(wr/name)!=value:raise ValueError('changed run output')
        if m['peak_rss_bytes']>8*1024**3:raise ValueError('8 GiB resource gate exceeded; preserve checkpoints')
        f=pl.read_parquet(wr/'predictions.parquet');checked_predictions(f);frames.append(f)
        measurements.append({'model':model,'scheme':scheme,'window':w,**{k:m[k] for k in ['seconds','peak_rss_bytes','rows']}})
    for w in sorted(set(t[2] for t in tasks)):
        assert_predictions([f.filter(pl.col('window')==w) for f in frames if w in f['window'].to_list()])
    return measurements

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['pilot','full'],required=True);a=p.parse_args()
    project=Path(__file__).resolve().parent.parent;root=project/'artifacts/research_v3_author'/VERSION
    freeze=json.loads((root/'freeze.json').read_text())
    for path,value in freeze['hashes'].items():
        if digest(path)!=value:raise ValueError('frozen source changed')
    out=project/'output/60分钟行业扩展';out.mkdir(exist_ok=True)
    lock=(root.parent/'training_mps.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if a.phase=='full':
        pilot=gate(root,PILOT)
        if not (root/'M1.json').exists():raise ValueError('pilot resource estimate missing')
    tasks=PILOT if a.phase=='pilot' else MATRIX
    atomic_json({'phase':a.phase,'status':'running','tasks':tasks},root/'queue.json')
    for i,(model,scheme,w) in enumerate(tasks):
        print({'queue':i+1,'total':len(tasks),'model':model,'scheme':scheme,'window':w},flush=True)
        log=root/f'logs/{model}_{scheme}_{w}.log';log.parent.mkdir(exist_ok=True)
        cmd=[sys.executable,str(project/'scripts/train_industry_core.py'),'--task','60m','--version',VERSION,'--model',model,'--scheme',scheme,'--seed','42','--window',str(w),'--resume']
        with log.open('a') as stream:
            result=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            atomic_json({'status':'failed','task':[model,scheme,w],'log':str(log)},root/'queue.json');raise RuntimeError(f'failed training; see {log}')
        measured=gate(root,[(model,scheme,w)])[0];print(measured,flush=True)
    measurements=gate(root,tasks)
    if a.phase=='pilot':
        ols={r['scheme']:r['seconds'] for r in measurements if r['model']=='ols'}
        neural=[r['seconds'] for r in measurements if r['model']=='lstm']
        # Scaling by expanding row counts; early stopping and MPS loads remain uncertain.
        estimate=sum(ols.values())*sum((1000+250*w)/1000 for w in range(5))+sum(neural)/3*5*sum((750+250*w)/750 for w in range(5))
        atomic_json({'status':'passed','measurements':measurements,'estimated_full_seconds':estimate,'estimate_method':'expanding training rows; mean pilot neural time for A/C; epochs may differ'},root/'M1.json')
    atomic_json({'status':'complete','phase':a.phase,'measurements':measurements},root/'queue.json')
    pl.DataFrame(measurements).write_csv(out/f'{a.phase}_resources.csv')
    print({'phase':a.phase,'status':'complete'},flush=True)

if __name__=='__main__':main()
