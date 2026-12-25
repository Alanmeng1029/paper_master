"""Outer coordinator for the immutable postdefense_v1 experiment workers."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import fcntl
import html
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import polars as pl
import psutil

from .io import atomic_json, rss_limit_bytes
from .postdefense import BASE, PROJECT, digest, read_freeze, verify_hashes, matrix, job_name, first_window_gate
from .postdefense_train import checked_predictions

LIMIT = rss_limit_bytes()
POLICY = dict(seed=42, bootstrap_replicates=5000, block_days=[5, 1, 10],
              volatility_quantiles=[.5, .9], stable_windows=4, holm_alpha=.05,
              benchmark_samples=4096, benchmark_batches=[1, 512], warmup_batches=10,
              timed_batches=50, rss_bytes=LIMIT, poll_seconds=1,
              primary_bootstrap='global_circular', sensitivity='within_window_circular',
              allow_log_mse_tradeoff=True)


def study_dir(root):
    return Path(root) / 'full_study_v1'


def queue():
    return sorted(matrix(), key=lambda j: (j['horizon'], j['window']))


def state(root, status, current, **extra):
    out = study_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(status=status, current=current,
                   updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), **extra)
    atomic_json(payload, out / 'status.json')
    page = ('<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="refresh" content="15">'
            '<title>双期限全量实验</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;background:#f5f7fa;color:#18304a}'
            'pre{white-space:pre-wrap;background:white;padding:24px;line-height:1.65}</style>'
            '<h1>双期限五窗口验证</h1><pre>' + html.escape(json.dumps(payload, ensure_ascii=False, indent=2)) + '</pre></html>')
    (out / 'task-board.html').write_text(page)
    # Main task board follows the new study; the pilot snapshot remains immutable.
    (Path(root) / 'task-board.html').write_text(page)
    atomic_json(payload, Path(root) / 'status.json')


@contextmanager
def training_locks():
    handles = []
    try:
        (BASE / 'industry_core_frozen_v1').mkdir(parents=True, exist_ok=True)
        for path in (BASE / 'training_mps.lock', BASE / 'industry_core_frozen_v1/training.lock'):
            handle = path.open('a'); handles.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        for handle in reversed(handles):
            handle.close()


def verify_job(root, job, reference=None):
    directory = Path(root) / 'runs' / job_name(job)
    meta = json.loads((directory / 'complete.json').read_text())
    expected = dict(job=job, freeze_hash=digest(Path(root) / 'freeze.json'),
                    input_validation_hash=digest(Path(root) / 'input_validation.json'))
    if meta['identity'] != expected:
        raise ValueError(f'job identity mismatch: {job_name(job)}')
    verify_hashes({str(directory / p): h for p, h in meta['hashes'].items()})
    if meta['peak_rss_bytes'] > LIMIT:
        raise ValueError(f'job resource gate failed: {job_name(job)}')
    frame = checked_predictions(pl.read_parquet(directory / 'predictions.parquet'), reference)
    frozen = read_freeze(root, verify=False)
    if sorted(frame['ts_code'].unique().to_list()) != frozen['members'][str(job['pool'])]:
        raise ValueError('prediction member coverage mismatch')
    if frame['window'].unique().to_list() != [job['window']] or frame.height != meta['rows']:
        raise ValueError('prediction window/row coverage mismatch')
    return meta, frame


def coverage(root, require_complete=False):
    rows, references = [], {}
    for job in queue():
        marker = Path(root) / 'runs' / job_name(job) / 'complete.json'
        row = {**job, 'stages': ','.join(job['stages']), 'status': 'pending'}
        if marker.exists():
            key = (job['pool'], job['horizon'], job['window'])
            meta, frame = verify_job(root, job, references.get(key))
            if key not in references:
                references[key] = frame
            row.update(status='reused_verified' if meta['reused'] else 'completed',
                       rows=meta['rows'], seconds=meta['seconds'], peak_rss_bytes=meta['peak_rss_bytes'])
        rows.append(row)
    if require_complete and any(r['status'] == 'pending' for r in rows):
        raise ValueError('full study requires all 330 specifications')
    return rows


def verify_p6(root, require_complete=False):
    result = []
    for w in (2, 3, 4):
        directory = Path(root) / f'unseen/window={w}'
        marker = directory / 'complete.json'
        if not marker.exists():
            if require_complete:
                raise ValueError(f'P6 window {w} missing')
            continue
        m = json.loads(marker.read_text())
        if m['status'] != 'passed' or m['freeze_hash'] != digest(Path(root) / 'freeze.json') or m['peak_rss_bytes'] > LIMIT:
            raise ValueError('P6 identity/resource gate failed')
        verify_hashes(m['source_hashes'])
        verify_hashes({str(directory / p): h for p, h in m['hashes'].items()})
        expected = {'ols_unseen', *(f'{k}_{s}' for k in ('ols','mlp','lstm') for s in ('universal','augmented'))}
        if {p.stem for p in directory.glob('*.parquet')} != expected:
            raise ValueError('P6 model coverage mismatch')
        reference = None
        for p in sorted(directory.glob('*.parquet')):
            frame = checked_predictions(pl.read_parquet(p), reference)
            reference = frame
            if frame['ts_code'].n_unique() != 16 or frame['window'].unique().to_list() != [w]:
                raise ValueError('P6 sample coverage mismatch')
        result.append(w)
    return result


def execution_identity(root):
    paths = [Path(__file__), PROJECT / 'scripts/run_postdefense_full_study.py']
    return dict(freeze_hash=digest(Path(root)/'freeze.json'),
                input_hash=digest(Path(root)/'input_validation.json'), policy=POLICY,
                source_hashes={str(p): digest(p) for p in paths},
                worker_environment=dict(OPENBLAS_NUM_THREADS='4', POLARS_MAX_THREADS='4', OMP_NUM_THREADS='4'))


def check_execution_identity(root):
    existing = json.loads((study_dir(root)/'execution_manifest.json').read_text())
    if existing != execution_identity(root):
        raise ValueError('outer execution source/policy identity changed')
    read_freeze(root)
    verify_hashes(json.loads((Path(root)/'input_validation.json').read_text())['hashes'])


def preflight(root, resume=False):
    root = Path(root)
    read_freeze(root)
    verify_hashes(json.loads((root/'input_validation.json').read_text())['hashes'])
    pilot = json.loads((root/'pilot_gate.json').read_text())
    if pilot['status'] != 'passed' or pilot['freeze_hash'] != digest(root/'freeze.json'):
        raise ValueError('matching pilot gate required')
    rows = coverage(root)
    verify_p6(root)
    out = study_dir(root); out.mkdir(exist_ok=True)
    manifest = out/'execution_manifest.json'
    identity = execution_identity(root)
    if manifest.exists():
        if not resume or json.loads(manifest.read_text()) != identity:
            raise ValueError('existing execution identity differs or --resume missing')
    else:
        atomic_json(identity, manifest)
    snapshot = out/'pilot_snapshot'
    if not snapshot.exists():
        snapshot.mkdir()
        shutil.copytree(root/'reports', snapshot/'reports')
        for name in ('status.json', 'task-board.html', 'pilot_gate.json'):
            shutil.copy2(root/name, snapshot/name)
        atomic_json({str(p.relative_to(snapshot)): digest(p) for p in snapshot.rglob('*') if p.is_file()}, snapshot/'snapshot_hashes.json')
    verify_hashes({str(snapshot/p): h for p,h in json.loads((snapshot/'snapshot_hashes.json').read_text()).items()})
    pl.DataFrame(rows).write_csv(out/'coverage.csv')
    count = sum(r['status'] != 'pending' for r in rows)
    state(root, 'ready', '冻结身份、输入与已有结果复核通过', completed=count, total=330, pending=330-count,
          milestones=['30分钟剩余四窗','60分钟首窗验收','60分钟剩余四窗','P6剩余窗口','诊断、测速与报告'])


def monitored_process(command, log_path, monitor_path, env, limit=LIMIT, interval=1.):
    """Poll process-tree RSS; this is not an OS-enforced hard allocation cap."""
    log_path, monitor_path = Path(log_path), Path(monitor_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter(); peak = 0
    with log_path.open('a') as log, monitor_path.open('a') as evidence:
        proc = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        ps = psutil.Process(proc.pid)
        def stop():
            try: os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError: pass
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try: os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                proc.wait()
        try:
            while proc.poll() is None:
                try:
                    processes = [ps, *ps.children(recursive=True)]
                    rss = sum(p.memory_info().rss for p in processes if p.is_running())
                except psutil.NoSuchProcess:
                    rss = 0
                peak = max(peak, rss)
                evidence.write(json.dumps(dict(seconds=time.perf_counter()-start, pid=proc.pid, tree_rss=rss))+'\n'); evidence.flush()
                if rss > limit:
                    stop()
                    raise MemoryError(f'RSS observed {rss} > {limit}; queue stopped; evidence {monitor_path}')
                time.sleep(interval)
        except BaseException:
            stop(); raise
        if proc.returncode:
            raise RuntimeError(f'worker exited {proc.returncode}; see {log_path}')
    return dict(seconds=time.perf_counter()-start, polled_peak_tree_rss=peak)


def run(root, resume):
    root = Path(root); out = study_dir(root)
    check_execution_identity(root)
    failure = out/'failure.json'
    if failure.exists() and json.loads(failure.read_text()).get('resource_limit'):
        raise RuntimeError('Prior RSS limit stop requires a reviewed resolution; automatic retry forbidden')
    env = dict(os.environ, PYTHONPATH=str(PROJECT/'src'), **execution_identity(root)['worker_environment'])
    current = 'preflight'; completed = 0
    try:
        with training_locks():
            for job in queue():
                current = job_name(job)
                marker = root/'runs'/current/'complete.json'
                if marker.exists():
                    if not resume:
                        raise ValueError('completed jobs require --resume')
                    verify_job(root, job); completed += 1
                    continue
                if job['window'] > 0:
                    gate = root/f"horizon={job['horizon']}_first_window_gate.json"
                    if not gate.exists(): first_window_gate(root, job['horizon'])
                    g = json.loads(gate.read_text())
                    if g['status'] != 'passed' or g['freeze_hash'] != digest(root/'freeze.json'):
                        raise ValueError('first-window gate mismatch')
                    verify_hashes(g['hashes'])
                state(root, 'running', current, completed=completed, total=330, pending=330-completed)
                name = current.replace('/','_')
                cmd = [sys.executable,'-m','intraday_volatility.postdefense_train','--root',str(root),'--job',json.dumps(job)]
                if resume: cmd += ['--resume']
                observed = monitored_process(cmd, out/'logs'/f'{name}.log', out/'logs'/f'{name}.rss.jsonl', env)
                verify_job(root, job); completed += 1
                atomic_json(observed, out/'logs'/f'{name}.monitor.json')
                print(json.dumps(dict(completed=completed,total=330,job=current,**observed)),flush=True)
            if os.environ.get('POSTDEFENSE_SKIP_P6', '0') == '1':
                p6_windows = []
            else:
                current = 'P6窗口2复核、窗口3/4续跑'
                state(root,'running',current,completed=completed,total=330)
                cmd=[sys.executable,'-m','intraday_volatility.postdefense_unseen','--root',str(root),'--full']
                if resume: cmd += ['--resume']
                monitored_process(cmd,out/'logs/p6.log',out/'logs/p6.rss.jsonl',env)
                p6_windows = verify_p6(root,require_complete=True)
            rows=coverage(root,require_complete=True)
            pl.DataFrame(rows).write_csv(out/'coverage.csv')
            atomic_json(dict(status='passed',completed=330,p6_windows=p6_windows,identity=execution_identity(root)),out/'training_gate.json')
            state(root,'training_complete','全量训练通过，诊断与测速待完成',completed=330,total=330,analysis='pending',benchmark='pending')
    except BaseException as exc:
        atomic_json(dict(job=current,error=str(exc),resource_limit=isinstance(exc,MemoryError),completed=completed),failure)
        state(root,'blocked' if isinstance(exc,MemoryError) else 'failed',current,error=str(exc),completed=completed,total=330)
        raise


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',required=True,choices=['preflight','run','analyze','benchmark','report'])
    p.add_argument('--root',type=Path,default=BASE/'postdefense_v1')
    p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true')
    args=p.parse_args(argv); root=args.root.resolve()
    if args.dry_run:
        jobs=queue(); done=sum((root/'runs'/job_name(j)/'complete.json').exists() for j in jobs)
        print(json.dumps(dict(phase=args.phase,total=len(jobs),existing_markers=done,remaining=len(jobs)-done,
                             order=['30m w1-4','60m w0 gate','60m w1-4','P6 w2-4','analysis','benchmark','report'])))
        return
    if args.phase=='preflight': preflight(root,args.resume)
    elif args.phase=='run': run(root,args.resume)
    else:
        check_execution_identity(root)
        if args.phase=='benchmark':
            from .full_study_inference import benchmark
            benchmark(root,args.resume)
        elif args.phase=='analyze':
            from .full_study_analysis import analyze
            analyze(root,args.resume)
        else:
            from .full_study_analysis import report
            report(root)


if __name__=='__main__': main()
