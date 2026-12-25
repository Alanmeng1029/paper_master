"""Approved 80-cell core study; retains the original 330-cell freeze unchanged."""
from __future__ import annotations

import argparse
from datetime import datetime
import html
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import polars as pl

from .postdefense import BASE,PROJECT,digest,read_freeze,verify_hashes,job_name
from .full_study import queue,verify_job,training_locks,monitored_process,LIMIT,POLICY
from .io import atomic_json


def output(root):return Path(root)/'core_study_v1'


def core_queue():
    return [j for j in queue() if j['pool']==81 and j['model'] in ('ols','xgboost','lstm','attention') and j['scheme'] in ('B','K')]


def identity(root):
    sources=[Path(__file__),PROJECT/'scripts/run_postdefense_core_study.py',Path(__file__).with_name('full_study.py'),
             Path(__file__).with_name('full_study_analysis.py'),Path(__file__).with_name('full_study_inference.py'),
             PROJECT/'scripts/report_fixed81_sample_heterogeneity.py',PROJECT/'scripts/report_industry_existing_robustness.py']
    return dict(scope='approved_core80',freeze_hash=digest(Path(root)/'freeze.json'),input_hash=digest(Path(root)/'input_validation.json'),
                policy=POLICY,queue=core_queue(),source_hashes={str(p):digest(p) for p in sources},
                main_family_sizes={'P2':8,'P5':18},unexecuted_hypotheses='p=1',
                deferred=['new fixed69 training','MLP','GRN','GRN+Attention','E/R training','P6 windows3/4'])


def check(root):
    read_freeze(root)
    verify_hashes(json.loads((Path(root)/'input_validation.json').read_text())['hashes'])
    if json.loads((output(root)/'execution_manifest.json').read_text())!=identity(root):raise ValueError('core80 identity changed')


def coverage(root,require_complete=False):
    rows=[];references={}
    for j in core_queue():
        row={**{k:v for k,v in j.items() if k!='stages'},'job':job_name(j),'status':'pending'}
        if (Path(root)/'runs'/job_name(j)/'complete.json').exists():
            key=(j['horizon'],j['window']);meta,f=verify_job(root,j,references.get(key))
            if key not in references:references[key]=f
            row.update(status='completed',rows=meta['rows'],seconds=meta['seconds'],peak_rss_bytes=meta['peak_rss_bytes'])
        rows.append(row)
    if require_complete and sum(r['status']=='completed' for r in rows)!=80:raise ValueError('core study requires all 80 cells')
    return rows


def state(root,status,current,**extra):
    out=output(root);out.mkdir(exist_ok=True)
    p=dict(scope='approved_core80',status=status,current=current,total=80,original_330_complete=False,
           updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),**extra)
    atomic_json(p,out/'status.json');atomic_json(p,Path(root)/'status.json')
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="refresh" content="15"><title>80项核心实验</title><style>body{font:16px system-ui;max-width:1050px;margin:40px auto;background:#f5f7fa}pre{white-space:pre-wrap;background:white;padding:24px;line-height:1.6}</style><h1>双期限五窗口：80项核心实验</h1><pre>'+html.escape(json.dumps(p,ensure_ascii=False,indent=2))+'</pre></html>'
    (out/'task-board.html').write_text(page);(Path(root)/'task-board.html').write_text(page)


def freeze(root,resume=False):
    root=Path(root);out=output(root);out.mkdir(exist_ok=True)
    read_freeze(root);verify_hashes(json.loads((root/'input_validation.json').read_text())['hashes'])
    rows=coverage(root);manifest=out/'execution_manifest.json'
    if manifest.exists():
        if not resume or json.loads(manifest.read_text())!=identity(root):raise ValueError('existing core manifest differs or --resume missing')
    else:atomic_json(identity(root),manifest)
    pl.DataFrame(rows).write_csv(out/'experiment_queue.csv')
    atomic_json(dict(scope='approved_core80',total=80,completed=sum(r['status']=='completed' for r in rows),
                     remaining=sum(r['status']=='pending' for r in rows),original_330_complete=False,source_freeze_hash=digest(root/'freeze.json')),
                out/'scope.json')
    state(root,'ready','80项核心方案已冻结',completed=sum(r['status']=='completed' for r in rows))


def first_gate(root,horizon):
    jobs=[j for j in core_queue() if j['horizon']==horizon and j['window']==0]
    if len(jobs)!=8:raise ValueError('core first-window matrix changed')
    reference=None;hashes={}
    for j in jobs:
        _,f=verify_job(root,j,reference);reference=f
        p=Path(root)/'runs'/job_name(j)/'complete.json';hashes[str(p)]=digest(p)
    atomic_json(dict(status='passed',horizon=horizon,cells=8,freeze_hash=digest(Path(root)/'freeze.json'),hashes=hashes),
                output(root)/f'horizon={horizon}_first_window_gate.json')


def run(root,resume=False):
    root=Path(root);out=output(root);check(root)
    failure=out/'failure.json'
    if failure.exists() and json.loads(failure.read_text()).get('resource_limit'):raise RuntimeError('resource failure requires reviewed resolution')
    env=dict(os.environ,PYTHONPATH=str(PROJECT/'src'),OPENBLAS_NUM_THREADS='4',POLARS_MAX_THREADS='4',OMP_NUM_THREADS='4')
    done=0;current='preflight'
    try:
        with training_locks():
            for j in core_queue():
                current=job_name(j);marker=root/'runs'/current/'complete.json'
                if marker.exists():
                    if not resume:raise ValueError('existing result requires --resume')
                    verify_job(root,j);done+=1;continue
                if j['window']>0:
                    first_gate(root,j['horizon'])
                state(root,'running',current,completed=done,remaining=80-done)
                cmd=[sys.executable,'-m','intraday_volatility.postdefense_train','--root',str(root),'--job',json.dumps(j)]
                if resume:cmd+=['--resume']
                name=current.replace('/','_')
                observed=monitored_process(cmd,out/'logs'/f'{name}.log',out/'logs'/f'{name}.rss.jsonl',env)
                verify_job(root,j);done+=1
                print(json.dumps(dict(completed=done,total=80,job=current,**observed)),flush=True)
            rows=coverage(root,True);pl.DataFrame(rows).write_csv(out/'coverage.csv')
            atomic_json(dict(status='passed',cells=80,freeze_hash=digest(root/'freeze.json')),out/'training_gate.json')
            state(root,'training_complete','80项训练通过，诊断与测速待完成',completed=80)
    except BaseException as exc:
        atomic_json(dict(job=current,error=str(exc),resource_limit=isinstance(exc,MemoryError),completed=done),failure)
        state(root,'blocked' if isinstance(exc,MemoryError) else 'failed',current,completed=done,error=str(exc));raise


def analyze(root,resume=False):
    from . import full_study_analysis as a
    from .full_study_inference import inference_diagnostics
    root=Path(root);check(root);out=output(root);dest=out/'analysis';dest.mkdir(exist_ok=True)
    rows=coverage(root);jobs=core_queue();frozen=read_freeze(root)
    a.write_csv(dest,'coverage',rows);a.summary_tables(root,dest,jobs)
    allowed={tuple(j[k] for k in ('pool','horizon','model','scheme')) for j in jobs}
    a.main_comparisons(root,dest,allowed)
    a.cluster_diagnostics(root,dest,frozen);a.attention_decomposition(root,dest,frozen)
    a.diagnostic_tables(root,dest,jobs)
    inference_diagnostics(root,resume,jobs,out)
    a.mode_comparisons(root,dest,out);a.guard_memory()
    inference_meta=json.loads((out/'inference/manifest.json').read_text())
    atomic_json(dict(status='passed',completed_specs=sum(r['status']=='completed' for r in rows),inference_count=inference_meta['job_count'],
        freeze_hash=digest(root/'freeze.json'),source_hashes=identity(root)['source_hashes'],
        hashes={str(p.relative_to(dest)):digest(p) for p in dest.rglob('*') if p.is_file() and p.name!='manifest.json'},
        inference_hashes={str(p):digest(p) for p in (out/'inference').rglob('*') if p.is_file()}),dest/'manifest.json')


def report(root):
    from . import full_study_analysis as a
    root=Path(root);check(root);out=output(root);rows=coverage(root);n=sum(r['status']=='completed' for r in rows)
    stages={}
    for name in ('analysis','benchmark'):
        p=out/name/'manifest.json'
        if p.exists():
            m=json.loads(p.read_text());verify_hashes(m['source_hashes']);verify_hashes({str(p.parent/k):v for k,v in m['hashes'].items()})
            if m['freeze_hash']!=digest(root/'freeze.json'):raise ValueError('stage freeze mismatch')
            if name=='analysis':verify_hashes(m['inference_hashes'])
            stages[name]=m
    complete=n==80 and 'analysis' in stages and 'benchmark' in stages and stages['analysis']['completed_specs']==80 and stages['analysis']['inference_count']==20 and stages['benchmark']['model_count']==8
    path=out/'analysis/comparisons.csv';comparisons=pl.read_csv(path).to_dicts() if path.exists() else []
    candidates=a.candidate_rows(comparisons);a.write_csv(out,'candidate_assessment',candidates);a.write_csv(out,'coverage',rows)
    lines=['# 80项核心实验：聚类与Attention','','研究范围为81股、OLS/XGBoost/LSTM/Attention、B/K、双期限五窗口。扩展结果单列。','',
           f'核心验收：{n}/80；交付状态：'+('通过' if complete else '未完成')+'。','',
           '统计沿用原股票等权、同步5日循环日期块5000次seed42，1/10日与窗口内抽块为敏感性。P2/P5 Holm族保留原大小8/18，取消的假设按p=1保留。',
           '历史测试期已被研究；30/60分钟布局不同。QLIKE改善而log-MSE退化只能称指标取舍。','','## 候选判断','','|比较|分级|正向窗|QLIKE改善|log-MSE改善|Holm p|','|---|---|---:|---:|---:|---:|']
    for r in candidates:lines.append(f"|{r['comparison']}|{r['category']}|{r['positive_windows']}/5|{r['qlike_improvement']:.6f}|{r['log_mse_improvement']:.6f}|{r['p_holm']}|")
    path=out/'analysis/summary.csv'
    if path.exists():
        lines+=['','## 实际覆盖损失','','|分钟|模型|输入|窗口|QLIKE|log-MSE|','|---|---|---|---|---:|---:|']
        for r in pl.read_csv(path).filter(pl.col('scope')=='pooled').to_dicts():lines.append(f"|{r['horizon']}|{r['model']}|{r['scheme']}|{r['windows']}|{r['qlike']:.6f}|{r['log_mse']:.6f}|")
    lines+=['','## 产物','','[逐窗及汇总比较](analysis/comparisons.csv) · [误差分解](analysis/attention_error_cells.csv) · [五窗误差贡献](analysis/attention_error_cells_pooled.csv) · [固定权重诊断](analysis/fixed_weight_comparisons.csv)',
            '', '[训练与检查点索引](analysis/training_resources.csv) · [预测成本](benchmark/summary.csv) · [聚类诊断](analysis/cluster_diagnostics.csv) · [实际覆盖](coverage.csv)',
            '', '模式诊断使用固定权重，不能代替重训消融或因果解释。误差格贡献分母为每股全部测试行，条件均值单列。8GiB门槛保持，RSS轮询不是系统硬限额。']
    if (out/'failure.json').exists():lines+=['','## 中断证据','',json.dumps(json.loads((out/'failure.json').read_text()),ensure_ascii=False)]
    a.plots(root,comparisons,out)
    for name in ('qlike_intervals','attention_contributions','prediction_cost'):
        if (out/f'{name}.png').exists():lines+=['',f'![{name}]({name}.png)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    atomic_json(dict(status='passed' if complete else 'incomplete',scope='approved_core80',completed=n,total=80,original_330_complete=False,
        analysis_models=stages.get('analysis',{}).get('inference_count',0),benchmark_models=stages.get('benchmark',{}).get('model_count',0),
        freeze_hash=digest(root/'freeze.json'),report_hash=digest(out/'REPORT.md')),out/'acceptance.json')
    failed=json.loads((out/'failure.json').read_text()) if (out/'failure.json').exists() else {}
    state(root,'complete' if complete else ('blocked' if failed.get('resource_limit') else 'incomplete'),
          '80项核心交付通过' if complete else '核心交付仍有缺项',completed=n,error=failed.get('error'))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',required=True,choices=['preflight','run','analyze','benchmark','report','all'])
    p.add_argument('--root',type=Path,default=BASE/'postdefense_v1');p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true')
    args=p.parse_args(argv);root=args.root.resolve()
    if args.dry_run:
        done=sum((root/'runs'/job_name(j)/'complete.json').exists() for j in core_queue())
        print(json.dumps(dict(total=80,completed=done,remaining=80-done,models=['ols','xgboost','lstm','attention'],horizons=[30,60],windows=list(range(5)))));return
    if args.phase=='preflight':freeze(root,args.resume)
    if args.phase in ('run','all'):run(root,args.resume)
    if args.phase in ('analyze','all'):analyze(root,args.resume)
    if args.phase in ('benchmark','all'):
        from .full_study_inference import benchmark
        check(root);benchmark(root,args.resume,models=('lstm','attention'),output_root=output(root))
    if args.phase in ('report','all'):report(root)


if __name__=='__main__':main()
