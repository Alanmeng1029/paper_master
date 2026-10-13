"""Pair 30m and 60m industry increments by stock and synchronized dates.

Different targets never share observation keys. A direct increment-difference
bootstrap complements, rather than replaces, each horizon's primary comparison.
"""
import json
from pathlib import Path
import numpy as np
import polars as pl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from intraday_volatility.industry_core import digest
from report_industry_existing_robustness import checked_predictions,loss_matrices,bootstrap_statistics,inference
from report_fixed81_sample_heterogeneity import build_bootstrap_weights


def increment(root,model):
    parts=[];hashes={}
    for scheme in ['B','D']:
        job=root/f'runs/task={"60m" if "60m" in root.name else "30m"}/model={model}/scheme={scheme}/seed=42'
        run=json.loads((job/'run.json').read_text())
        if run['status']!='complete' or run['completed_windows']!=list(range(5)):raise ValueError('incomplete horizon')
        path=job/'predictions.parquet';hashes[str(path)]=digest(path)
        parts.append(checked_predictions(pl.read_parquet(path)))
    b,d=parts;checked_predictions(b,d)
    return b.select('ts_code','trade_date','window').with_columns(pl.Series('qlike',b['qlike']-d['qlike']),pl.Series('log_mse',b['log_mse']-d['log_mse'])),hashes


def main():
    project=Path(__file__).resolve().parent.parent;root=project/'artifacts/research_v3_author'
    out=project/'output/60分钟行业扩展/跨期限比较';out.mkdir(parents=True,exist_ok=True)
    rows=[];stock_rows=[];input_hashes={};cache={}
    for model in ['ols','lstm']:
        f30,h30=increment(root/'industry_core_frozen_v1',model);f60,h60=increment(root/'industry_core_60m_frozen_v1',model)
        input_hashes.update(h30);input_hashes.update(h60)
        common=sorted(set(f30['trade_date'])&set(f60['trade_date']))
        if set(f30['ts_code'])!=set(f60['ts_code']) or len(set(f30['ts_code']))!=69:raise ValueError('different stock members')
        mats=[]
        for f in [f30,f60]:
            dates,stocks,counts,values=loss_matrices(f.filter(pl.col('trade_date').is_in(common)),['qlike','log_mse'])
            if dates!=common:raise ValueError('date order differs')
            mats.append((stocks,counts,values))
        if mats[0][0]!=mats[1][0]:raise ValueError('stock order differs')
        for metric in ['qlike','log_mse']:
            for block in [5,1,10]:
                if block not in cache:cache[block]=build_bootstrap_weights(common,block,5000,42)
                stats=[bootstrap_statistics(v[metric],n,cache[block]) for _,n,v in mats]
                point=float((stats[1][0]-stats[0][0]).mean());draws=(stats[1][1]-stats[0][1]).mean(axis=1)
                rows.append({'model':model,'metric':metric,'block_days':block,'family':'exploratory_cross_horizon','increment30':float(stats[0][0].mean()),'increment60':float(stats[1][0].mean()),'definition':'60m industry increment minus 30m industry increment','common_dates':len(common),'rows30':f30.filter(pl.col('trade_date').is_in(common)).height,'rows60':f60.filter(pl.col('trade_date').is_in(common)).height,'excluded_noncommon_date_rows30':f30.filter(~pl.col('trade_date').is_in(common)).height,'excluded_noncommon_date_rows60':f60.filter(~pl.col('trade_date').is_in(common)).height,**inference(point,draws)})
                if block==5:
                    for i,code in enumerate(mats[0][0]):stock_rows.append({'model':model,'metric':metric,'ts_code':code,'increment30':float(stats[0][0][i]),'increment60':float(stats[1][0][i]),'difference60_minus30':float(stats[1][0][i]-stats[0][0][i])})
    pl.DataFrame(rows).write_csv(out/'increment_difference.csv');pl.DataFrame(stock_rows).write_csv(out/'stock_increment_difference.csv')
    # Original 81-stock fits evaluated on the exact 69-stock keys, separately labeled.
    manifest_path=root/'reports_current/horizon=60/manifest.json';manifest=json.loads(manifest_path.read_text());input_hashes[str(manifest_path)]=digest(manifest_path);bridges=[]
    members=sorted(pl.read_parquet(root/'industry_core_60m_frozen_v1/members.parquet')['ts_code'].to_list())
    for model in ['ols','lstm']:
        for scheme,legacy in [('A','universal'),('B','augmented')]:
            paths=[Path(p) for p in manifest['input_hashes'] if f'model={model}/scheme={legacy}/' in p and p.endswith('/predictions.parquet')]
            if len(paths)!=1:raise ValueError('ambiguous old 81 reference')
            path=paths[0]
            if digest(path)!=manifest['input_hashes'][str(path)]:raise ValueError('old reference changed')
            input_hashes[str(path)]=digest(path)
            old=checked_predictions(pl.read_parquet(path).filter(pl.col('ts_code').is_in(members)))
            new=checked_predictions(pl.read_parquet(root/f'industry_core_60m_frozen_v1/runs/task=60m/model={model}/scheme={scheme}/seed=42/predictions.parquet'))
            checked_predictions(old,new)
            for label,frame,trained in [('old81_on69',old,81),('new69',new,69)]:
                stat=frame.group_by('ts_code').agg(pl.col('qlike','log_mse').mean())
                bridges.append({'model':model,'scheme':scheme,'reference':label,'trained_members':trained,'evaluated_members':69,'rows':frame.height,'qlike':stat['qlike'].mean(),'log_mse':stat['log_mse'].mean(),'interpretation':'whole training specification reference; not pure membership effect'})
    pl.DataFrame(bridges).write_csv(out/'old81_reference_on69.csv')
    report=['# 30/60分钟行业增量对照','', '对每个期限分别构造B−D损失，再按共同股票、共同原点日期同步重采样，期限内部仍按各自合格记录平均。不把不同长度的RV目标逐键配对；本表为探索性直接差异，正值表示60分钟行业增量较大，不表示60分钟预测损失总体更低。','', '|模型|30分钟增量|60分钟增量|60−30增量差|5日块95%区间|p（未校正）|','|---|---:|---:|---:|---|---:|']
    for r in rows:
        if r['metric']=='qlike' and r['block_days']==5:report.append(f"|{r['model']}|{r['increment30']:.9f}|{r['increment60']:.9f}|{r['improvement']:.9f}|[{r['ci_low']:.9f},{r['ci_high']:.9f}]|{r['p_raw']:.4f}|")
    report += ['', '1/10日块、log-MSE及逐股结果见CSV。原81股模型限制到新69股共同评价键的参照另表列示，训练成员与完整执行规格差异均不能混称新增行业效应。30分钟行业LSTM为20步day布局，60分钟为80步block布局；因此期限增量差也可能包含序列组织与优化差异。没有额外种子、全量基准重跑或资格变更。']
    (out/'REPORT.md').write_text('\n'.join(report)+'\n')
    fig,ax=plt.subplots(figsize=(6,3.5));x=np.arange(2)
    for offset,horizon,color in [(-.16,'increment30','#174d70'),(.16,'increment60','#bd793d')]:
        selected=[r for r in rows if r['metric']=='qlike' and r['block_days']==5];ax.bar(x+offset,[r[horizon] for r in selected],.32,label=horizon,color=color)
    ax.axhline(0,color='gray',linewidth=.8);ax.set_xticks(x,['OLS','LSTM']);ax.set_ylabel('Stock-equal QLIKE industry increment');ax.legend(frameon=False);fig.tight_layout();fig.savefig(out/'industry_horizons.png',dpi=180);fig.savefig(out/'industry_horizons.pdf');plt.close(fig)
    input_hashes[str(Path(__file__).resolve())]=digest(Path(__file__).resolve())
    (out/'validation.json').write_text(json.dumps({'status':'passed','input_hashes':input_hashes,'output_hashes':{str(p):digest(p) for p in out.iterdir() if p.is_file() and p.name!='validation.json'}},ensure_ascii=False,indent=2))
    print({'status':'passed','cross_horizon_comparisons':len(rows)},flush=True)

if __name__=='__main__':main()
