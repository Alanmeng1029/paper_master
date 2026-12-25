import json
import os
from pathlib import Path
import sys
from datetime import date

import numpy as np
import polars as pl
import pytest

from intraday_volatility import full_study as fs
from intraday_volatility.postdefense import digest, job_name


def test_dry_run_has_no_side_effects(tmp_path,monkeypatch,capsys):
    def forbidden(*args,**kwargs): raise AssertionError('process started')
    monkeypatch.setattr(fs.subprocess,'Popen',forbidden)
    root=tmp_path/'absent'
    fs.main(['--phase','run','--root',str(root),'--dry-run'])
    assert not root.exists()
    assert json.loads(capsys.readouterr().out)['remaining']==330


def test_double_lock_contention(tmp_path,monkeypatch):
    (tmp_path/'industry_core_frozen_v1').mkdir()
    monkeypatch.setattr(fs,'BASE',tmp_path)
    with fs.training_locks():
        with pytest.raises(BlockingIOError):
            with fs.training_locks(): pass
    with fs.training_locks(): pass


def test_monitor_records_failure_and_memory_limit(tmp_path):
    env=dict(os.environ)
    with pytest.raises(RuntimeError,match='exited 3'):
        fs.monitored_process([sys.executable,'-c','raise SystemExit(3)'],tmp_path/'exit.log',tmp_path/'exit.jsonl',env,interval=.01)
    with pytest.raises(MemoryError,match='queue stopped'):
        fs.monitored_process([sys.executable,'-c','import time; a=bytearray(1000000); time.sleep(5)'],tmp_path/'rss.log',tmp_path/'rss.jsonl',env,limit=1,interval=.01)
    rows=[json.loads(s) for s in (tmp_path/'rss.jsonl').read_text().splitlines()]
    assert any(r['tree_rss']>1 for r in rows)


def test_later_window_cannot_start_before_first_gate(tmp_path,monkeypatch):
    job=dict(pool=81,horizon=60,model='ols',scheme='B',window=1,stages=['P2'])
    monkeypatch.setattr(fs,'queue',lambda:[job])
    monkeypatch.setattr(fs,'check_execution_identity',lambda root:None)
    monkeypatch.setattr(fs,'execution_identity',lambda root:dict(worker_environment={}))
    (tmp_path/'industry_core_frozen_v1').mkdir()
    monkeypatch.setattr(fs,'BASE',tmp_path)
    def gate(*args): raise ValueError('missing true first window')
    monkeypatch.setattr(fs,'first_window_gate',gate)
    monkeypatch.setattr(fs,'monitored_process',lambda *args:pytest.fail('worker must not start'))
    with pytest.raises(ValueError,match='missing true first window'): fs.run(tmp_path,True)
    assert json.loads((fs.study_dir(tmp_path)/'failure.json').read_text())['completed']==0


def test_missing_coverage_cannot_pass(tmp_path,monkeypatch):
    monkeypatch.setattr(fs,'queue',lambda:[dict(pool=81,horizon=30,model='ols',scheme='B',window=0,stages=['P2'])])
    with pytest.raises(ValueError,match='all 330'):fs.coverage(tmp_path,require_complete=True)
    with pytest.raises(ValueError,match='P6 window'):fs.verify_p6(tmp_path,require_complete=True)


def test_changed_prediction_hash_is_rejected(tmp_path,monkeypatch):
    job=dict(pool=81,horizon=30,model='ols',scheme='B',window=0,stages=['P2'])
    (tmp_path/'freeze.json').write_text('{}');(tmp_path/'input_validation.json').write_text('{}')
    d=tmp_path/'runs'/job_name(job);d.mkdir(parents=True)
    f=pl.DataFrame(dict(ts_code=['a'],trade_date=[date(2020,1,1)],target_trade_date=[date(2020,1,1)],session=['AM'],time_block=[0],window=[0],target_log_rv=[1.],prediction_log_rv=[.9]))
    f.write_parquet(d/'predictions.parquet')
    identity=dict(job=job,freeze_hash=digest(tmp_path/'freeze.json'),input_validation_hash=digest(tmp_path/'input_validation.json'))
    meta=dict(identity=identity,hashes={'predictions.parquet':digest(d/'predictions.parquet')},rows=1,peak_rss_bytes=1,reused=False)
    (d/'complete.json').write_text(json.dumps(meta))
    monkeypatch.setattr(fs,'read_freeze',lambda *a,**k:dict(members={'81':['a']}))
    fs.verify_job(tmp_path,job)
    f.with_columns(pl.lit(.8).alias('prediction_log_rv')).write_parquet(d/'predictions.parquet')
    with pytest.raises(ValueError,match='changed'):fs.verify_job(tmp_path,job)


def test_thresholds_are_fit_only_and_contributions_add():
    from intraday_volatility.full_study_analysis import frozen_thresholds,contribution_cells
    from intraday_volatility.postdefense_train import checked_predictions
    values=np.arange(40,dtype=float);zero=np.zeros(40,dtype=bool)
    first=frozen_thresholds(values,zero,1,3,4)
    values[12:]=99999
    np.testing.assert_array_equal(first,frozen_thresholds(values,zero,1,3,4))
    f=pl.DataFrame(dict(ts_code=['a']*4+['b']*4,trade_date=[date(2020,1,1)]*8,
        target_trade_date=[date(2020,1,1)]*8,session=['AM']*8,time_block=[0,1,2,3]*2,
        window=[0]*8,target_log_rv=[-3.,-2.,-1.,0.]*2,prediction_log_rv=[-4.,-1.8,-.5,1.]*2))
    b=checked_predictions(f);c=checked_predictions(f.with_columns((pl.col('prediction_log_rv')+.1).alias('prediction_log_rv')))
    rows=contribution_cells(b,c,{'a':[-2.,-.5],'b':[-2.,-.5]})
    assert len(rows)==24 and sum(r['count'] for r in rows)==8
    for metric in ('qlike','log_mse'):
        actual=sum(r[f'{metric}_contribution'] for r in rows)/2
        np.testing.assert_allclose(actual,b[metric].mean()-c[metric].mean(),atol=1e-12)


def test_window_bootstrap_preserves_window_sample_counts():
    from intraday_volatility.full_study_analysis import within_window_weights
    dates=list(range(11));windows=[0]*7+[1]*4
    weights=within_window_weights(dates,windows,5,reps=100,seed=42)
    np.testing.assert_array_equal(weights[:,:7].sum(1),7)
    np.testing.assert_array_equal(weights[:,7:].sum(1),4)
    np.testing.assert_array_equal(weights,within_window_weights(dates,windows,5,reps=100,seed=42))


def test_benchmark_keys_are_fixed_and_stock_balanced():
    from datetime import timedelta
    from intraday_volatility.full_study_inference import stratified_keys
    rows=[]
    for code in ('a','b','c'):
        for day in range(30):
            for block in range(8):rows.append(dict(ts_code=code,trade_date=date(2020,1,1)+timedelta(days=day),
                target_trade_date=date(2020,1,1)+timedelta(days=day),session='AM' if block<4 else 'PM',time_block=block%4,window=0))
    f=pl.DataFrame(rows);keys=stratified_keys(f,n=150)
    assert keys.equals(stratified_keys(f.reverse(),n=150))
    assert keys.unique().height==150
    assert keys.group_by('ts_code').len()['len'].to_list()==[50,50,50]
    for part in keys.partition_by('ts_code'):
        assert part['trade_date'].n_unique()>10 and part['session'].n_unique()==2


def test_benchmark_synchronizes_each_timed_call():
    from intraday_volatility.full_study_inference import synchronized_timings
    events=[]
    times=synchronized_timings(lambda i:events.append('action'),lambda:events.append('sync'),warmup=2,repeats=3)
    assert len(times)==3 and min(times)>=0
    assert events==['action','action','sync']+['sync','action','sync']*3


def test_partial_results_never_get_candidate_support():
    from intraday_volatility.full_study_analysis import candidate_rows
    base=dict(family='P5',scope='pooled',method='global_circular',block_days=5,comparison='30_attention_architecture_B',windows='0',improvement=.1,ci_low=.05,p_holm=.001)
    rows=candidate_rows([{**base,'metric':'qlike'},{**base,'metric':'log_mse'}])
    assert not rows[0]['qlike_supported'] and rows[0]['category']=='覆盖未完成，暂不分级'


def test_resource_failure_stops_queue_and_forbids_automatic_retry(tmp_path,monkeypatch):
    jobs=[dict(pool=81,horizon=30,model='ols',scheme=s,window=0,stages=['P2']) for s in ('B','K')]
    monkeypatch.setattr(fs,'queue',lambda:jobs)
    monkeypatch.setattr(fs,'check_execution_identity',lambda root:None)
    monkeypatch.setattr(fs,'execution_identity',lambda root:dict(worker_environment={}))
    (tmp_path/'industry_core_frozen_v1').mkdir();monkeypatch.setattr(fs,'BASE',tmp_path)
    calls=[]
    def fail(*args):calls.append(args);raise MemoryError('simulated RSS stop')
    monkeypatch.setattr(fs,'monitored_process',fail)
    with pytest.raises(MemoryError):fs.run(tmp_path,True)
    assert len(calls)==1
    assert json.loads((fs.study_dir(tmp_path)/'status.json').read_text())['status']=='blocked'
    with pytest.raises(RuntimeError,match='automatic retry forbidden'):fs.run(tmp_path,True)
    assert len(calls)==1
