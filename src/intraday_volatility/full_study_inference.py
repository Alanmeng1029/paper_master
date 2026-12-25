"""Isolated fixed-weight diagnostics and synchronized MPS prediction benchmarks."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
from pathlib import Path
import sys
import time

import numpy as np
import polars as pl

from .postdefense import PROJECT,KEYS,context,stock_features,read_freeze,digest,verify_hashes,job_name
from .postdefense_train import checked_predictions,load_model,predict
from .fixed81_neural_data import split_for_neural
from .full_study import study_dir,queue,training_locks,monitored_process,POLICY,LIMIT,verify_job
from .io import atomic_json,atomic_parquet,peak_rss_bytes


def test_stock_frames(root,spec):
    frozen,codes,keys,channels,zero=context(root,spec)
    dates=[datetime.date.fromisoformat(d) for d in frozen['calendar']]
    start,end,finish=frozen['windows'][spec['window']]
    for i,code in enumerate(codes):
        frame=stock_features(spec,code,i,keys,channels,zero)
        parts,_=split_for_neural(frame,dates,start,end,finish,240//spec['horizon'],250)
        yield code,parts['test'].with_columns(pl.lit(spec['window']).alias('window'))


def diagnostic_identity(root,job):
    source=Path(root)/'runs'/job_name(job)/'complete.json'
    return dict(freeze_hash=digest(Path(root)/'freeze.json'),source_complete_hash=digest(source),
                inference_source_hash=digest(Path(__file__)),job=job)


def diagnostic_worker(root,job,out):
    import torch
    torch.set_num_threads(1)
    source=Path(root)/'runs'/job_name(job)
    _,reference=verify_job(root,job)
    spec=json.loads((source/'model.json').read_text())['spec']
    model,stats=load_model(source/'checkpoints',spec)
    reloaded,reloaded_stats=load_model(source/'checkpoints',spec)
    modes=['learned','uniform','last'] if job['model'] in ('attention','attention_grn') else ['learned']
    pieces={m:[] for m in modes};histograms=[];edges=np.linspace(0,1,51)
    for code,frame in test_stock_frames(root,spec):
        x=frame.select(spec['feature_columns']).to_numpy();values={m:[] for m in modes};count=np.zeros(50,dtype=np.int64)
        with torch.inference_mode():
            for offset in range(0,len(x),512):
                v=torch.tensor((x[offset:offset+512]-stats['x_mean'])/np.sqrt(stats['x_variance']),dtype=torch.float32)
                pred,weights,gate=model(v,diagnostics=True)
                values['learned'].append(pred.numpy().ravel().astype(float)*np.sqrt(stats['y_variance'])+stats['y_mean'])
                if gate is not None:
                    g=gate.numpy()
                    if not np.isfinite(g).all() or g.min()<0 or g.max()>1:raise ValueError('invalid gate')
                    count+=np.histogram(g,edges)[0]
                for mode in modes[1:]:
                    pred=model(v,attention_mode=mode)
                    values[mode].append(pred.numpy().ravel().astype(float)*np.sqrt(stats['y_variance'])+stats['y_mean'])
        base=frame.select(KEYS+['target_log_rv'])
        learned=np.concatenate(values['learned'])
        np.testing.assert_allclose(learned,predict(reloaded,reloaded_stats,x,job['model']),rtol=1e-6,atol=1e-6)
        for mode in modes:pieces[mode].append(base.with_columns(pl.Series('prediction_log_rv',np.concatenate(values[mode]))))
        if count.sum():
            if count.sum()!=len(x)*spec['sequence_length']*64:raise ValueError('gate sample count mismatch')
            histograms.append(dict(ts_code=code,count=count.tolist(),total=int(count.sum()),frequency=(count/count.sum()).tolist()))
        if peak_rss_bytes()>LIMIT:raise MemoryError('diagnostic RSS exceeded')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for mode in modes:
        f=checked_predictions(pl.concat(pieces[mode]),reference)
        if mode=='learned':np.testing.assert_allclose(f['prediction_log_rv'],reference['prediction_log_rv'],rtol=1e-6,atol=1e-6)
        atomic_parquet(f,out/f'{mode}.parquet')
    if histograms:atomic_json(dict(edges=edges.tolist(),stocks=histograms,equal_stock_frequency=np.mean([s['frequency'] for s in histograms],axis=0).tolist()),out/'gate_histogram.json')
    atomic_json(dict(identity=diagnostic_identity(root,job),modes=modes,rows=reference.height,
                     peak_rss_bytes=peak_rss_bytes(),
                     hashes={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='complete.json'}),out/'complete.json')


def inference_diagnostics(root,resume=False,jobs=None,output_root=None):
    root=Path(root);out=study_dir(root) if output_root is None else Path(output_root);count=0
    env=dict(os.environ,PYTHONPATH=str(PROJECT/'src'),OPENBLAS_NUM_THREADS='2',POLARS_MAX_THREADS='2',OMP_NUM_THREADS='1')
    with training_locks():
        for job in (queue() if jobs is None else jobs):
            if job['pool']!=81 or job['model'] not in ('attention','grn','attention_grn'):continue
            if not (root/'runs'/job_name(job)/'complete.json').exists():continue
            dest=out/'inference'/job_name(job).removeprefix('pool=81/')
            marker=dest/'complete.json';identity=diagnostic_identity(root,job)
            if marker.exists():
                m=json.loads(marker.read_text())
                if not resume or m['identity']!=identity:raise ValueError('diagnostic resume identity mismatch')
                verify_hashes({str(dest/p):h for p,h in m['hashes'].items()});count+=1;continue
            name=job_name(job).replace('/','_')
            cmd=[sys.executable,'-m','intraday_volatility.full_study_inference','--worker','diagnostic','--root',str(root),'--job',json.dumps(job),'--output',str(dest)]
            monitored_process(cmd,out/'logs'/f'diag_{name}.log',out/'logs'/f'diag_{name}.rss.jsonl',env)
            m=json.loads(marker.read_text())
            if m['identity']!=identity or m['peak_rss_bytes']>LIMIT:raise ValueError('diagnostic worker verification failed')
            verify_hashes({str(dest/p):h for p,h in m['hashes'].items()});count+=1
            print(json.dumps(dict(diagnostic_completed=count,job=job_name(job))),flush=True)
    manifests={str(p.relative_to(out/'inference')):digest(p) for p in (out/'inference').rglob('complete.json')}
    atomic_json(dict(job_count=count,source_hash=digest(Path(__file__)),markers=manifests),out/'inference/manifest.json')


def stratified_keys(frame,n=4096,seed=42):
    """Round-robin stocks; within stock round-robin date/session/block strata."""
    f=frame.select(KEYS).sort(KEYS)
    if f.unique().height!=f.height or f.height<n:raise ValueError('invalid benchmark sampling frame')
    rng=np.random.default_rng(seed);streams=[]
    for stock in f.partition_by('ts_code',maintain_order=True):
        dates=sorted(stock['trade_date'].unique().to_list())
        buckets={d:min(4,i*5//len(dates)) for i,d in enumerate(dates)}
        stock=stock.with_columns(pl.Series('_date_bucket',[buckets[d] for d in stock['trade_date']]))
        strata=stock.partition_by(['_date_bucket','session','time_block'],maintain_order=True)
        shuffled=[g.drop('_date_bucket')[rng.permutation(g.height).tolist()].to_dicts() for g in strata]
        positions=[0]*len(strata);rows=[]
        while len(rows)<stock.height:
            for i in rng.permutation(len(strata)):
                if positions[i]<len(shuffled[i]):
                    rows.append(shuffled[i][positions[i]]);positions[i]+=1
        streams.append(rows)
    selected=[];positions=[0]*len(streams)
    while len(selected)<n:
        for i in rng.permutation(len(streams)):
            if positions[i]<len(streams[i]):
                selected.append(streams[i][positions[i]]);positions[i]+=1
                if len(selected)==n:break
    return pl.DataFrame(selected).with_row_index('sample_order')


def benchmark_batches(x,batch_size,count):
    return [x[(np.arange(batch_size)+i*batch_size)%len(x)] for i in range(count)]


def synchronized_timings(action,synchronize,warmup=10,repeats=50):
    for i in range(warmup):action(i)
    synchronize();elapsed=[]
    for i in range(repeats):
        synchronize();start=time.perf_counter();action(i);synchronize()
        elapsed.append(time.perf_counter()-start)
    return elapsed


def benchmark_worker(root,job,keys_path,out):
    import torch
    from .fixed81_estimators import require_accelerator, sync_device, empty_device_cache, device_memory_stats
    torch.set_num_threads(4);device=require_accelerator()
    source=Path(root)/'runs'/job_name(job)
    _,reference=verify_job(root,job)
    spec=json.loads((source/'model.json').read_text())['spec']
    chosen=pl.read_parquet(keys_path)
    pieces=[]
    for code,frame in test_stock_frames(root,spec):
        selected=chosen.filter(pl.col('ts_code')==code).join(frame,on=KEYS,how='left',validate='1:1')
        if selected.height:pieces.append(selected)
    sample=pl.concat(pieces).sort('sample_order')
    if sample.height!=4096 or sample.select(spec['feature_columns']).null_count().sum_horizontal().item():raise ValueError('benchmark keys not fully reconstructed')
    x=sample.select(spec['feature_columns']).to_numpy()
    model,stats=load_model(source/'checkpoints',spec,device)
    restored,reloaded_stats=load_model(source/'checkpoints',spec,device)
    actual=predict(model,stats,x,job['model']);again=predict(restored,reloaded_stats,x,job['model'])
    np.testing.assert_allclose(actual,again,rtol=1e-6,atol=1e-6)
    expected=chosen.join(reference,on=KEYS,how='left',validate='1:1').sort('sample_order')['prediction_log_rv'].to_numpy()
    np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-6)
    del restored;sync_device(device);empty_device_cache(device)
    records=[]
    for batch in (1,512):
        raw=benchmark_batches(x,batch,50)
        normalized=[torch.tensor((a-stats['x_mean'])/np.sqrt(stats['x_variance']),dtype=torch.float32,device=device) for a in raw]
        for path in ('forward','end_to_end'):
            with torch.inference_mode():
                def action(i):
                    if path=='forward':return model(normalized[i%50])
                    v=torch.tensor((raw[i%50]-stats['x_mean'])/np.sqrt(stats['x_variance']),dtype=torch.float32,device=device)
                    return model(v).cpu().numpy().astype(float)*np.sqrt(stats['y_variance'])+stats['y_mean']
                elapsed=synchronized_timings(action,lambda:sync_device(device))
            records.append(dict(horizon=job['horizon'],model=job['model'],scheme=job['scheme'],window=0,batch_size=batch,path=path,
                median_ms=float(np.median(elapsed)*1000),p95_ms=float(np.quantile(elapsed,.95)*1000),
                observations_per_second=float(batch/np.mean(elapsed)),seconds=elapsed,
                peak_rss_bytes=peak_rss_bytes(),
                **device_memory_stats(device)))
        del normalized
        sync_device(device);empty_device_cache(device)
    if peak_rss_bytes()>LIMIT:raise MemoryError('benchmark RSS exceeded')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    atomic_json(records,out/'timings.json')
    atomic_json(dict(identity=diagnostic_identity(root,job),keys_hash=digest(Path(keys_path)),device=str(device),
                     hashes={'timings.json':digest(out/'timings.json')}),out/'complete.json')


def benchmark(root,resume=False,models=('lstm','attention','grn','attention_grn'),output_root=None):
    root=Path(root);study=study_dir(root) if output_root is None else Path(output_root)
    out=study/'benchmark';out.mkdir(exist_ok=True)
    env=dict(os.environ,PYTHONPATH=str(PROJECT/'src'),OPENBLAS_NUM_THREADS='4',POLARS_MAX_THREADS='4',OMP_NUM_THREADS='4')
    records=[];count=0
    with training_locks():
        for h in (30,60):
            base_job=next(j for j in queue() if (j['pool'],j['horizon'],j['model'],j['scheme'],j['window'])==(81,h,'lstm','B',0))
            if not (root/'runs'/job_name(base_job)/'complete.json').exists():continue
            _,reference=verify_job(root,base_job)
            keypath=out/f'horizon={h}_keys.parquet'
            selected=stratified_keys(reference)
            if keypath.exists():
                if not selected.equals(pl.read_parquet(keypath)):raise ValueError('benchmark key manifest differs')
            else:atomic_parquet(selected,keypath)
            for model in models:
                for scheme in ('B','K'):
                    job=next(j for j in queue() if (j['pool'],j['horizon'],j['model'],j['scheme'],j['window'])==(81,h,model,scheme,0))
                    if not (root/'runs'/job_name(job)/'complete.json').exists():continue
                    dest=out/f'horizon={h}/model={model}/scheme={scheme}';marker=dest/'complete.json'
                    if marker.exists():
                        m=json.loads(marker.read_text())
                        if not resume or m['identity']!=diagnostic_identity(root,job) or m['keys_hash']!=digest(keypath):raise ValueError('benchmark resume mismatch')
                        verify_hashes({str(dest/p):v for p,v in m['hashes'].items()})
                    else:
                        name=f'bench_{h}_{model}_{scheme}'
                        cmd=[sys.executable,'-m','intraday_volatility.full_study_inference','--worker','benchmark','--root',str(root),'--job',json.dumps(job),'--keys',str(keypath),'--output',str(dest)]
                        monitored_process(cmd,study/'logs'/f'{name}.log',study/'logs'/f'{name}.rss.jsonl',env)
                    count+=1
                    records.extend({k:v for k,v in r.items() if k!='seconds'} for r in json.loads((dest/'timings.json').read_text()))
                    print(json.dumps(dict(benchmark_completed=count,horizon=h,model=model,scheme=scheme)),flush=True)
    if records:pl.DataFrame(records).write_csv(out/'summary.csv')
    atomic_json(dict(status='passed',model_count=count,freeze_hash=digest(root/'freeze.json'),
        host=dict(platform=platform.platform(),machine=platform.machine(),python=sys.version,
                  logical_cpus=os.cpu_count(),load_average=os.getloadavg()),
        source_hashes={str(Path(__file__)):digest(Path(__file__))},
        hashes={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}),out/'manifest.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker',choices=['diagnostic','benchmark'],required=True)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--job',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--keys',type=Path)
    a=p.parse_args()
    if a.worker=='diagnostic':diagnostic_worker(a.root,json.loads(a.job),a.output)
    else:benchmark_worker(a.root,json.loads(a.job),a.keys,a.output)
