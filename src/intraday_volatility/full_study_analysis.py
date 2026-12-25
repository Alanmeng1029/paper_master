"""Versioned full-window analysis, independent of immutable training workers."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

from .postdefense import PROJECT, KEYS, read_freeze, digest, verify_hashes, panel, job_name
from .postdefense_cluster import loo_channel
from .postdefense_train import checked_predictions
from .postdefense_report import comparison_specs, holm_with_missing
from .full_study import study_dir, coverage, verify_p6, state, POLICY, LIMIT, queue
from .io import atomic_json, peak_rss_bytes

sys.path.insert(0,str(PROJECT/'scripts'))
from report_fixed81_sample_heterogeneity import build_bootstrap_weights
from report_industry_existing_robustness import loss_matrices, bootstrap_statistics, inference


def write_csv(out,name,rows):
    if rows: pl.DataFrame(rows,infer_schema_length=None).write_csv(out/f'{name}.csv')


def guard_memory():
    if peak_rss_bytes() > LIMIT:
        raise MemoryError('analysis RSS exceeded limit; no success marker permitted')


def arm(root,pool,horizon,model,scheme,subset=None):
    frames=[]
    for w in range(5):
        p=Path(root)/f'runs/pool={pool}/horizon={horizon}/model={model}/scheme={scheme}/window={w}'
        if (p/'complete.json').exists():
            frame=checked_predictions(pl.read_parquet(p/'predictions.parquet'))
            if subset is not None:
                frame=frame.filter(pl.col('ts_code').is_in(subset))
                if sorted(frame['ts_code'].unique().to_list())!=sorted(subset):
                    raise ValueError('predeclared subset is incomplete')
            frames.append(frame)
    return checked_predictions(pl.concat(frames)) if frames else None


def within_window_weights(dates,windows,block,reps=5000,seed=42):
    """Each window retains its original sampled date count; no cross-window blocks."""
    windows=np.asarray(windows)
    if len(windows)!=len(dates): raise ValueError('window/date length mismatch')
    result=np.zeros((reps,len(dates)),dtype=np.float32)
    rng=np.random.default_rng(seed)
    for w in sorted(np.unique(windows)):
        idx=np.flatnonzero(windows==w); n=len(idx)
        starts=rng.integers(0,n,size=(reps,int(np.ceil(n/block))))
        sampled=((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
        np.add.at(result,(np.arange(reps)[:,None],idx[sampled]),1)
    return result


def paired_contrast(frames,coefficients):
    if not frames or any(f is None for f in frames): return None
    sets=[set(f['window'].unique().to_list()) for f in frames]
    if any(s!=sets[0] for s in sets): return None
    for f in frames[1:]: checked_predictions(f,frames[0])
    return frames[0].select(KEYS).with_columns(*[
        pl.Series(m,sum(c*f[m].to_numpy() for c,f in zip(coefficients,frames,strict=True)))
        for m in ('qlike','log_mse')])


def infer_contrast(frame,info,cache):
    rows=[]
    windows=sorted(frame['window'].unique().to_list())
    for scope,part in [('pooled',frame),*[(f'window={w}',frame.filter(pl.col('window')==w)) for w in windows]]:
        dates,names,counts,values=loss_matrices(part,['qlike','log_mse'])
        mappings=part.select('trade_date','window').unique()
        if mappings['trade_date'].n_unique()!=mappings.height: raise ValueError('overlapping OOS windows')
        lookup=dict(mappings.iter_rows());win=[lookup[d] for d in dates]
        methods=['global_circular','within_window_circular'] if scope=='pooled' and len(windows)>1 else ['global_circular']
        for method in methods:
            for block in POLICY['block_days']:
                key=(tuple(dates),tuple(win),method,block)
                if key not in cache:
                    # Keep cache bounded; all comparisons still regenerate identical seed42 draws.
                    if len(cache)>=18: cache.clear()
                    cache[key]=(build_bootstrap_weights(dates,block,5000,42) if method=='global_circular'
                                else within_window_weights(dates,win,block))
                for metric in ('qlike','log_mse'):
                    stock,draws=bootstrap_statistics(values[metric],counts,cache[key])
                    rows.append(dict(**info,scope=scope,windows=','.join(map(str,sorted(part['window'].unique().to_list()))),
                        method=method,block_days=block,metric=metric,stocks=len(names),
                        **inference(float(stock.mean()),draws.mean(1)),positive_stock_fraction=float((stock>0).mean()),
                        p_holm=None,planned_family_size=None))
        guard_memory()
    return rows


def frozen_thresholds(values,zero,start,end,bins):
    fit=np.asarray(values)[start*bins:end*bins]
    selected=fit[~np.asarray(zero)[start*bins:end*bins]]
    if not len(selected) or not np.isfinite(selected).all():raise ValueError('invalid fitting-only threshold sample')
    return np.quantile(selected,[.5,.9])


def contribution_cells(base,candidate,thresholds):
    """Every stock has all 12 cells, including empty ones with zero contribution."""
    checked_predictions(candidate,base)
    rows=[]
    for code in sorted(base['ts_code'].unique().to_list()):
        b=base.filter(pl.col('ts_code')==code); c=candidate.filter(pl.col('ts_code')==code)
        y=b['target_log_rv'].to_numpy(); q50,q90=thresholds[code]
        regime=np.where(y<q50,'low',np.where(y<q90,'mid','high'))
        ub=y-b['prediction_log_rv'].to_numpy()>=0
        uc=y-c['prediction_log_rv'].to_numpy()>=0
        direction=np.where(ub,np.where(uc,'both_under','baseline_only_under'),np.where(uc,'candidate_only_under','both_over'))
        for g in ('low','mid','high'):
            for d in ('both_under','baseline_only_under','candidate_only_under','both_over'):
                mask=(regime==g)&(direction==d); count=int(mask.sum())
                row=dict(ts_code=code,regime=g,direction=d,count=count,total=b.height,frequency=count/b.height,q50=float(q50),q90=float(q90))
                for metric in ('qlike','log_mse'):
                    bv=b[metric].to_numpy();cv=c[metric].to_numpy()
                    row[f'{metric}_contribution']=float((bv[mask]-cv[mask]).sum()/b.height)
                    row[f'{metric}_baseline_conditional']=float(bv[mask].mean()) if count else None
                    row[f'{metric}_candidate_conditional']=float(cv[mask].mean()) if count else None
                rows.append(row)
    return rows


def summary_tables(root,out,jobs=None):
    summaries,stocks,resources=[],[],[]
    seen=set()
    for job in (queue() if jobs is None else jobs):
        key=tuple(job[k] for k in ('pool','horizon','model','scheme'))
        directory=Path(root)/'runs'/job_name(job)
        if not (directory/'complete.json').exists():continue
        meta=json.loads((directory/'complete.json').read_text()); m=json.loads((directory/'model.json').read_text())
        audit=m['training'];audit=audit.get('training',audit)
        epochs=audit.get('epochs',[])
        params=audit.get('parameter_count')
        if params is None and job['model']=='lstm':params=4*128*(m['spec']['channels']+128)+8*128+4*64*(128+64)+8*64+65
        if job['model'] in ('ols','har'):params=m['spec']['width']+1
        resources.append({**{k:v for k,v in job.items() if k!='stages'},'reused':meta['reused'],'job_seconds':meta['seconds'],
            'peak_rss_gib':meta['peak_rss_bytes']/2**30,'best_epoch_zero_based':audit.get('best_epoch'),
            'epochs_run':len(epochs) if epochs else None,'selected_trees':audit.get('selected_trees'),'parameters':params,
            'epoch_seconds_median':float(np.median([e['epoch_seconds'] for e in epochs])) if epochs else None,
            'recorded_epoch_seconds_sum':sum(e['epoch_seconds'] for e in epochs) if epochs else None,
            'prediction_path':str(directory/'predictions.parquet'),'checkpoint_path':str(directory/'checkpoints')})
        if key in seen:continue
        seen.add(key); f=arm(root,*key)
        for scope,part in [('pooled',f),*[(f'window={w}',f.filter(pl.col('window')==w)) for w in sorted(f['window'].unique().to_list())]]:
            by=part.group_by('ts_code').agg(pl.col('qlike','log_mse').mean(),pl.len().alias('rows'))
            info=dict(zip(('pool','horizon','model','scheme'),key));info['scope']=scope
            summaries.append(dict(**info,qlike=by['qlike'].mean(),log_mse=by['log_mse'].mean(),rows=part.height,stocks=by.height,windows=','.join(map(str,sorted(part['window'].unique().to_list())))))
            stocks.extend({**info,**r} for r in by.to_dicts())
    write_csv(out,'summary',summaries);write_csv(out,'per_stock',stocks);write_csv(out,'training_resources',resources)
    return summaries


def main_comparisons(root,out,allowed_arms=None):
    rows=[];cache={}
    specs=comparison_specs()
    for spec in specs:
        if allowed_arms is not None and any(tuple(t[:4]) not in allowed_arms for t in spec['terms']):continue
        selected=[arm(root,*t[:4]) for t in spec['terms']]
        contrast=paired_contrast(selected,[t[4] for t in spec['terms']])
        if contrast is None:continue
        rows+=infer_contrast(contrast,dict(family=spec['family'],comparison=spec['comparison']),cache)
        print(json.dumps(dict(analysis='comparison',name=spec['comparison'])),flush=True)
    for family in ('P1','P2','P4','P5'):
        total=sum(s['family']==family for s in specs)
        for method in ('global_circular','within_window_circular'):
            holm_with_missing([r for r in rows if r['family']==family and r['scope']=='pooled' and r['metric']=='qlike' and r['block_days']==5 and r['method']==method],total)
    write_csv(out,'comparisons',rows)
    return rows


def cluster_diagnostics(root,out,frozen):
    from sklearn.metrics import adjusted_rand_score
    rows=[];correlations=[]
    for h in (30,60):
        data,keys=panel(root,h,frozen);bins=240//h
        for w,(start,end,finish) in enumerate(frozen['windows']):
            labels={};previous={}
            for pool in (81,69):
                directory=Path(root)/f'inputs/horizon={h}/pool={pool}/window={w}'
                a=json.loads((directory/'audit.json').read_text());codes=frozen['members'][str(pool)]
                partition=dict(np.load(directory/'partition.npz'));labels[pool]=partition['labels']
                indices=[frozen['members']['81'].index(c) for c in codes]
                channel,_,_=loo_channel(data['values'][:,indices],labels[pool])
                fit=slice(start*bins,(end-250)*bins);market=data['market'][fit]
                for i,c in enumerate(codes):
                    v=channel[fit,i]
                    corr=float(np.corrcoef(v,market)[0,1]) if v.std()>0 and market.std()>0 else None
                    correlations.append(dict(horizon=h,window=w,pool=pool,ts_code=c,cluster_market_correlation=corr))
                rows.append(dict(horizon=h,window=w,pool=pool,k=a['actual_k'],silhouette=a['silhouette'],
                                 largest_cluster_fraction=max(a['group_sizes'])/pool,group_sizes=','.join(map(str,a['group_sizes'])),
                                 fallback_fraction=a['fallback_fraction'],ari_previous=a['ari_previous']))
            common=[frozen['members']['81'].index(c) for c in frozen['members']['69']]
            ari=float(adjusted_rand_score(labels[69],labels[81][common]))
            for r in rows[-2:]:r['cross_pool_common69_ari']=ari
    write_csv(out,'cluster_diagnostics',rows);write_csv(out,'cluster_market_correlations',correlations)


def pool_diagnostics(root,out,frozen):
    rows=[];composition=[];cache={};core=frozen['members']['69'];extra=sorted(set(frozen['members']['81'])-set(core))
    for h in (30,60):
        for model in ('ols','xgboost','mlp','lstm'):
            for scheme in ('B','K'):
                for label,subset in [('all81',None),('common69',core),('additional12',extra)]:
                    f=arm(root,81,h,model,scheme,subset)
                    if f is None:continue
                    for scope,part in [('pooled',f),*[(f'window={w}',f.filter(pl.col('window')==w)) for w in sorted(f['window'].unique().to_list())]]:
                        v=part.group_by('ts_code').agg(pl.col('qlike','log_mse').mean())
                        composition.append(dict(horizon=h,model=model,scheme=scheme,evaluation_members=label,scope=scope,qlike=v['qlike'].mean(),log_mse=v['log_mse'].mean(),stocks=v.height))
            for label,terms in [
                ('common69_training_setup_B',[(69,'B',1),(81,'B',-1)]),
                ('pool69_cluster',[(69,'B',1),(69,'K',-1)]),
                ('common69_cross_pool_cluster_increment',[(81,'B',1),(81,'K',-1),(69,'B',-1),(69,'K',1)])]:
                selected=[arm(root,p,h,model,s,core) for p,s,_ in terms]
                contrast=paired_contrast(selected,[c for _,_,c in terms])
                if contrast is not None:
                    rows+=infer_contrast(contrast,dict(family='auxiliary',comparison=f'{h}_{model}_{label}'),cache)
    write_csv(out,'pool_composition',composition);write_csv(out,'pool_comparisons',rows)


def attention_decomposition(root,out,frozen):
    rows=[];threshold_rows=[]
    for h in (30,60):
        data,keys=panel(root,h,frozen);bins=240//h
        for scheme in ('B','K'):
            base=arm(root,81,h,'lstm',scheme);candidate=arm(root,81,h,'attention',scheme)
            if base is None or candidate is None:continue
            common=sorted(set(base['window'].unique().to_list())&set(candidate['window'].unique().to_list()))
            for w in common:
                b=base.filter(pl.col('window')==w);c=candidate.filter(pl.col('window')==w)
                checked_predictions(c,b)
                start,end,_=frozen['windows'][w];thresholds={}
                for i,code in enumerate(frozen['members']['81']):
                    thresholds[code]=frozen_thresholds(data['values'][:,i],data['zero'][:,i],start,end-250,bins)
                    threshold_rows.append(dict(horizon=h,scheme=scheme,window=w,ts_code=code,q50=thresholds[code][0],q90=thresholds[code][1],fit_end_exclusive=frozen['calendar'][end-250]))
                cells=contribution_cells(b,c,thresholds)
                for metric in ('qlike','log_mse'):
                    actual=sum(r[f'{metric}_contribution'] for r in cells)/81
                    expected=(b.group_by('ts_code').agg(pl.col(metric).mean())[metric].mean()-c.group_by('ts_code').agg(pl.col(metric).mean())[metric].mean())
                    np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-12)
                rows.extend(dict(horizon=h,scheme=scheme,window=w,**r) for r in cells)
    write_csv(out,'volatility_thresholds',threshold_rows);write_csv(out,'attention_error_cells_per_stock',rows)
    if rows:
        frame=pl.DataFrame(rows)
        aggregate=frame.group_by('horizon','scheme','window','regime','direction').agg(
            pl.col('count').sum(),pl.col('frequency','qlike_contribution','log_mse_contribution').mean(),
            pl.col('qlike_baseline_conditional','qlike_candidate_conditional','log_mse_baseline_conditional','log_mse_candidate_conditional').mean(),
            (pl.col('count')>0).sum().alias('stocks_with_cell'))
        aggregate.sort('horizon','scheme','window','regime','direction').write_csv(out/'attention_error_cells.csv')
        pooled=frame.group_by('horizon','scheme','ts_code','regime','direction').agg(
            pl.col('count','total').sum(),
            *[(pl.col(f'{m}_contribution')*pl.col('total')).sum().alias(f'{m}_difference_sum') for m in ('qlike','log_mse')],
            *[(pl.col(f'{m}_{side}_conditional').fill_null(0)*pl.col('count')).sum().alias(f'{m}_{side}_sum')
              for m in ('qlike','log_mse') for side in ('baseline','candidate')])
        pooled=pooled.with_columns((pl.col('count')/pl.col('total')).alias('frequency'),
            *[(pl.col(f'{m}_difference_sum')/pl.col('total')).alias(f'{m}_contribution') for m in ('qlike','log_mse')],
            *[pl.when(pl.col('count')>0).then(pl.col(f'{m}_{side}_sum')/pl.col('count')).otherwise(None).alias(f'{m}_{side}_conditional')
              for m in ('qlike','log_mse') for side in ('baseline','candidate')])
        pooled.write_csv(out/'attention_error_cells_pooled_per_stock.csv')
        pooled.group_by('horizon','scheme','regime','direction').agg(pl.col('count').sum(),
            pl.col('frequency','qlike_contribution','log_mse_contribution').mean(),
            (pl.col('count')>0).sum().alias('stocks_with_cell')).sort('horizon','scheme','regime','direction').write_csv(out/'attention_error_cells_pooled.csv')


def p6_analysis(root,out):
    summaries=[];comparisons=[];cache={}
    present=verify_p6(root)
    names=['ols_unseen',*(f'{k}_{s}' for k in ('ols','mlp','lstm') for s in ('universal','augmented'))]
    frames={}
    for name in names:
        parts=[pl.read_parquet(Path(root)/f'unseen/window={w}/{name}.parquet') for w in present]
        if not parts:continue
        f=checked_predictions(pl.concat(parts));frames[name]=f
        for scope,part in [('pooled',f),*[(f'window={w}',f.filter(pl.col('window')==w)) for w in present]]:
            by=part.group_by('ts_code').agg(pl.col('qlike','log_mse').mean())
            summaries.append(dict(model=name,scope=scope,windows=','.join(map(str,sorted(part['window'].unique().to_list()))),qlike=by['qlike'].mean(),log_mse=by['log_mse'].mean(),rows=part.height,stocks=by.height))
    for left,right in [('ols_unseen',n) for n in names[1:]]+[(f'{m}_universal',f'{m}_augmented') for m in ('ols','mlp','lstm')]:
        if left not in frames or right not in frames:continue
        c=paired_contrast([frames[left],frames[right]],[1,-1])
        comparisons+=infer_contrast(c,dict(family='P6_auxiliary',comparison=f'{left}_minus_{right}'),cache)
    write_csv(out,'p6_summary',summaries);write_csv(out,'p6_comparisons',comparisons)


def diagnostic_tables(root,out,jobs=None):
    channels=[];positions=[]
    for job in (queue() if jobs is None else jobs):
        path=Path(root)/'runs'/job_name(job)
        if not (path/'complete.json').exists():continue
        diag=json.loads((path/'diagnostics.json').read_text())['stocks']
        info={k:v for k,v in job.items() if k!='stages'}
        baseline=np.mean([s['diagnostic_modes_mean']['base'] for s in diag],axis=0)
        for name in diag[0]['perturbation_mean']:
            value=np.mean([s['perturbation_mean'][name] for s in diag],axis=0)
            channels.append(dict(**info,mode=f'replace_{name}',qlike=float(value[0]),log_mse=float(value[1]),qlike_increase=float(value[0]-baseline[0])))
        for field in ('gradient_abs_standardized_mean','gradient_abs_raw','attention_mean','gate_mean'):
            if diag[0].get(field) is None:continue
            value=np.mean([s[field] for s in diag],axis=0)
            if value.ndim==2:value=value.mean(1)
            positions.extend(dict(**info,quantity=field,position=i,value=float(v)) for i,v in enumerate(value))
    write_csv(out,'channel_diagnostics',channels);write_csv(out,'position_diagnostics',positions)


def analyze(root,resume=False):
    root=Path(root);out=study_dir(root)/'analysis';out.mkdir(exist_ok=True)
    frozen=read_freeze(root);rows=coverage(root);write_csv(out,'coverage',rows)
    summary_tables(root,out)
    main_comparisons(root,out)
    cluster_diagnostics(root,out,frozen)
    pool_diagnostics(root,out,frozen)
    attention_decomposition(root,out,frozen)
    p6_analysis(root,out)
    diagnostic_tables(root,out)
    # Learned/uniform/last predictions and empirical gate distributions use CPU
    # inference in an isolated process to keep native runtimes separate.
    from .full_study_inference import inference_diagnostics
    inference_diagnostics(root,resume)
    mode_comparisons(root,out)
    guard_memory()
    paths=[p for p in out.rglob('*') if p.is_file() and p.name!='manifest.json']
    inference_root=study_dir(root)/'inference'
    inference_meta=json.loads((inference_root/'manifest.json').read_text())
    atomic_json(dict(status='passed',completed_specs=sum(r['status']!='pending' for r in rows),
        inference_count=inference_meta['job_count'],
        inference_hashes={str(p):digest(p) for p in inference_root.rglob('*') if p.is_file()},
        freeze_hash=digest(root/'freeze.json'),source_hashes={str(Path(__file__)):digest(Path(__file__)),
        str(PROJECT/'scripts/report_fixed81_sample_heterogeneity.py'):digest(PROJECT/'scripts/report_fixed81_sample_heterogeneity.py'),
        str(PROJECT/'scripts/report_industry_existing_robustness.py'):digest(PROJECT/'scripts/report_industry_existing_robustness.py'),
        str(Path(__file__).with_name('full_study_inference.py')):digest(Path(__file__).with_name('full_study_inference.py'))},
        hashes={str(p.relative_to(out)):digest(p) for p in paths}),out/'manifest.json')


def mode_comparisons(root,out,study=None):
    rows=[];cache={}
    for h in (30,60):
        for model in ('attention','attention_grn'):
            for scheme in ('B','K'):
                directories=sorted(((study_dir(root) if study is None else Path(study))/'inference').glob(f'horizon={h}/model={model}/scheme={scheme}/window=*'))
                complete=[d for d in directories if (d/'complete.json').exists()]
                if not complete:continue
                frames={mode:checked_predictions(pl.concat([pl.read_parquet(d/f'{mode}.parquet') for d in complete])) for mode in ('learned','uniform','last')}
                for mode in ('uniform','last'):
                    c=paired_contrast([frames[mode],frames['learned']],[1,-1])
                    rows+=infer_contrast(c,dict(family='fixed_weight_auxiliary',comparison=f'{h}_{model}_{scheme}_{mode}_minus_learned'),cache)
    write_csv(out,'fixed_weight_comparisons',rows)


def candidate_rows(comparisons):
    result=[]
    for r in comparisons:
        if r['family'] not in ('P1','P2','P4','P5') or r['scope']!='pooled' or r['method']!='global_circular' or r['block_days']!=5 or r['metric']!='qlike':continue
        related=[v for v in comparisons if v['comparison']==r['comparison'] and v['method']=='global_circular' and v['block_days']==5]
        window_rows=[v for v in related if v['scope'].startswith('window=') and v['metric']=='qlike']
        positive=sum(v['improvement']>0 for v in window_rows)
        log=next(v for v in related if v['scope']=='pooled' and v['metric']=='log_mse')
        full=r['windows']=='0,1,2,3,4'
        supported=full and r['improvement']>0 and r['ci_low']>0 and r['p_holm'] is not None and r['p_holm']<.05
        category=('保留为主候选' if positive>=4 and log['improvement']>=0 else '限定条件使用') if supported else '证据不足或负向'
        if not full:category='覆盖未完成，暂不分级'
        result.append(dict(comparison=r['comparison'],category=category,qlike_supported=supported,positive_windows=positive,
                           evaluated_windows=len(window_rows),qlike_improvement=r['improvement'],log_mse_improvement=log['improvement'],
                           log_mse_tradeoff=log['improvement']<0,p_holm=r['p_holm']))
    return result


def report(root):
    root=Path(root);out=study_dir(root);analysis=out/'analysis'
    frozen=read_freeze(root);rows=coverage(root);p6=verify_p6(root)
    completed=sum(r['status']!='pending' for r in rows)
    manifests={}
    for stage in ('analysis','benchmark'):
        path=out/stage/'manifest.json'
        if path.exists():
            m=json.loads(path.read_text());verify_hashes(m['source_hashes'])
            verify_hashes({str(path.parent/p):h for p,h in m['hashes'].items()})
            if stage=='analysis':verify_hashes(m['inference_hashes'])
            if m['freeze_hash']!=digest(root/'freeze.json'):raise ValueError('analysis/benchmark freeze differs')
            manifests[stage]=m
    comparisons=pl.read_csv(analysis/'comparisons.csv').to_dicts() if (analysis/'comparisons.csv').exists() else []
    candidates=candidate_rows(comparisons);write_csv(out,'candidate_assessment',candidates)
    full=(completed==330 and p6==[2,3,4] and all(k in manifests for k in ('analysis','benchmark'))
          and manifests['analysis']['completed_specs']==330 and manifests['analysis'].get('inference_count')==60
          and manifests['benchmark'].get('model_count')==16)
    lines=['# 双期限五窗口：全量验证与成本评估','',
           f'实际验收：{completed}/330个共享模型规格；P6已完成窗口：{p6}。全量交付状态：'+('通过' if full else '未完成')+'。','',
           '主指标QLIKE；log-MSE辅助。股票内先平均后股票等权，五窗不做窗口简单等权。主5日同步循环日期块5000次，1/10日敏感性；窗口内抽块另列。',
           '原样本选池与全样本截尾限制保留。历史测试期已被研究；30/60分钟采用不同布局，不能将跨期限差异仅归因于期限。','',
           '## 候选分级','', '|比较|分级|正向窗口|QLIKE改善|log-MSE改善|Holm p|','|---|---|---:|---:|---:|---:|']
    for r in candidates:
        lines.append(f"|{r['comparison']}|{r['category']}|{r['positive_windows']}/{r['evaluated_windows']}|{r['qlike_improvement']:.6f}|{r['log_mse_improvement']:.6f}|{r['p_holm']}|")
    lines += ['', '分级按期限与比较分别给出；交互项是信息增量交互，不是独立模型排行榜。QLIKE获支持但log-MSE退化的候选列为限定条件使用。',
              '', '## 诊断解释边界','',
              '共同69股比较固定评测成员，但训练成员、簇与同伴集合可能变化；LSTM还包含batch1024/2048的优化路径差异。跨池结果不能称为纯聚类效应。',
              'Attention误差贡献按每股全部测试样本为分母，12格严格加回总改善；条件组均值另列，并披露组内有样本股票数。波动阈值只用验证前拟合段非零观测。',
              'learned/uniform/last与门控直方图是固定权重预测依赖诊断，不是重训反事实或因果证据。',
              '', '## 产物索引','',
              '- [逐窗和五窗损失](analysis/summary.csv)、[主比较及敏感性](analysis/comparisons.csv)',
              '- [股票池组成](analysis/pool_composition.csv)、[共同69股配对](analysis/pool_comparisons.csv)',
              '- [聚类诊断](analysis/cluster_diagnostics.csv)、[簇与市场相关](analysis/cluster_market_correlations.csv)',
              '- [Attention误差贡献](analysis/attention_error_cells.csv)、[拟合段阈值](analysis/volatility_thresholds.csv)',
              '- [固定权重模式比较](analysis/fixed_weight_comparisons.csv)、[P6结果](analysis/p6_summary.csv)',
              '- [训练成本与检查点索引](analysis/training_resources.csv)、[预测成本](benchmark/summary.csv)',
              '- [全量覆盖](coverage.csv)、[首窗快照](pilot_snapshot/reports/ACCEPTANCE.md)',
              '', 'RSS采用每秒进程树轮询与工作进程最终峰值核验；轮询不等同于操作系统硬限额。未完成项不填入零收益或以交集代替。']
    summary_path=analysis/'summary.csv'
    if summary_path.exists():
        lines+=['','## 实际覆盖的股票等权损失','','|池|分钟|模型|输入|已完成窗口|QLIKE|log-MSE|','|---|---|---|---|---|---:|---:|']
        for r in pl.read_csv(summary_path).filter(pl.col('scope')=='pooled').to_dicts():
            lines.append(f"|{r['pool']}|{r['horizon']}|{r['model']}|{r['scheme']}|{r['windows']}|{r['qlike']:.6f}|{r['log_mse']:.6f}|")
        lines+=['','覆盖窗口不同的行不能直接用于模型优劣结论；正式比较仅使用窗口集合及全部预测键均一致的配对。']
    resources_path=analysis/'training_resources.csv'
    if resources_path.exists():
        resources=pl.read_csv(resources_path)
        lines+=['','## 资源记录','',f"已验收作业耗时合计{resources['job_seconds'].sum()/3600:.2f}小时，含复用核验与诊断；最高单作业RSS {resources['peak_rss_gib'].max():.3f} GiB。不同早停轮数的作业总时间不等于同等轮数的训练成本。"]
    p6_path=analysis/'p6_summary.csv'
    if p6_path.exists():
        lines+=['','## P6固定16股','','|模型|已完成窗口|QLIKE|log-MSE|','|---|---|---:|---:|']
        for r in pl.read_csv(p6_path).filter(pl.col('scope')=='pooled').to_dicts():
            lines.append(f"|{r['model']}|{r['windows']}|{r['qlike']:.6f}|{r['log_mse']:.6f}|")
    failure=out/'failure.json'
    if failure.exists():lines+=['','## 保留的中断证据','',json.dumps(json.loads(failure.read_text()),ensure_ascii=False)]
    plots(root,comparisons)
    for name in ('qlike_intervals','attention_contributions','prediction_cost'):
        if (out/f'{name}.png').exists():lines += ['',f'![{name}]({name}.png)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write_csv(out,'coverage',rows)
    atomic_json(dict(status='passed' if full else 'incomplete',completed_specs=completed,total_specs=330,p6_windows=p6,
                     analysis_available='analysis' in manifests,benchmark_available='benchmark' in manifests,
                     freeze_hash=digest(root/'freeze.json'),report_hash=digest(out/'REPORT.md')),out/'acceptance.json')
    old=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {}
    state(root,'complete' if full else ('blocked' if old.get('status')=='blocked' else 'incomplete'),
          '双期限全量验收通过' if full else '已输出实际覆盖报告，尚未达到全量完成条件',completed=completed,total=330,p6_windows=p6,
          blockers=[] if full else [json.loads(failure.read_text())['error'] if failure.exists() else '训练、诊断或测速尚有缺项'])


def plots(root,comparisons,output=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']='DejaVu Sans'
    out=study_dir(root) if output is None else Path(output)
    selected=[r for r in comparisons if r['scope']=='pooled' and r['method']=='global_circular' and r['block_days']==5 and r['metric']=='qlike' and r['family']!='diagnostic']
    if selected:
        fig,ax=plt.subplots(figsize=(11,max(5,len(selected)*.27)))
        for i,r in enumerate(selected):ax.plot([r['ci_low'],r['ci_high']],[i,i],color='#59768b');ax.plot(r['improvement'],i,'o',color='#157a6e')
        ax.set_yticks(range(len(selected)),[r['comparison'] for r in selected],fontsize=7)
        ax.axvline(0,color='gray',lw=.8);ax.set_xlabel('QLIKE improvement (positive favors extension); 95% CI')
        fig.tight_layout();fig.savefig(out/'qlike_intervals.png',dpi=160);plt.close(fig)
    path=out/'analysis/attention_error_cells.csv'
    if path.exists():
        f=pl.read_csv(path).filter(pl.col('scheme')=='B')
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for h,ax in zip((30,60),axes):
            part=f.filter(pl.col('horizon')==h)
            if part.is_empty():
                ax.text(.5,.5,f'{h}m: no completed paired checkpoints',ha='center',va='center',transform=ax.transAxes)
                ax.set_axis_off();continue
            for regime in ('low','mid','high'):
                g=part.filter(pl.col('regime')==regime).group_by('window').agg(pl.col('qlike_contribution').sum()).sort('window')
                if g.height:ax.plot(g['window'],g['qlike_contribution'],'o-',label=regime)
            ax.axhline(0,color='gray',lw=.8);ax.set_title(f'{h}m Attention-B vs LSTM-B');ax.set_xlabel('Window')
            ax.set_ylabel('Contribution to QLIKE improvement');ax.set_xticks(sorted(part['window'].unique().to_list()));ax.legend()
        fig.tight_layout();fig.savefig(out/'attention_contributions.png',dpi=160);plt.close(fig)
    path=out/'benchmark/summary.csv'
    if path.exists():
        f=pl.read_csv(path).filter((pl.col('scheme')=='B')&(pl.col('batch_size')==512)&(pl.col('path')=='end_to_end'))
        fig,ax=plt.subplots(figsize=(10,4)); labels=[f"{r['horizon']}m {r['model']}" for r in f.to_dicts()]
        ax.bar(labels,f['median_ms']);ax.set_ylabel('Median latency per batch (ms)');ax.tick_params(axis='x',labelrotation=30)
        fig.tight_layout();fig.savefig(out/'prediction_cost.png',dpi=160);plt.close(fig)
