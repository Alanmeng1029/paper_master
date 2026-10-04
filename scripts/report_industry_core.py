"""Independently recompute paired, stock-equal losses and date-block inference."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import polars as pl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from intraday_volatility.industry_core import VERSION,digest,assert_predictions
from intraday_volatility.evaluation import add_losses
from report_fixed81_sample_heterogeneity import build_bootstrap_weights,bootstrap_exploratory_contrasts
from intraday_volatility.io import atomic_json,atomic_parquet


def bootstrap(frame,block=5):
    daily=frame.group_by('trade_date','ts_code').agg(pl.col('improvement').sum().alias('value'),pl.len().alias('n'))
    dates=sorted(daily['trade_date'].unique().to_list());codes=sorted(daily['ts_code'].unique().to_list())
    ix={d:i for i,d in enumerate(dates)};cx={c:i for i,c in enumerate(codes)}
    values=np.zeros((len(dates),len(codes)));counts=np.zeros_like(values)
    for d,c,v,n in daily.iter_rows():values[ix[d],cx[c]]=v;counts[ix[d],cx[c]]=n
    weights=build_bootstrap_weights(dates,block,5000,42)
    number=weights@counts
    if (number==0).any():raise ValueError('bootstrap stock without rows')
    draws=(weights@values/number).mean(axis=1)
    point=(values.sum(axis=0)/counts.sum(axis=0)).mean()
    lo,hi=np.quantile(draws,[.025,.975])
    # Null-centered, two-sided bootstrap test for the identical stock-equal statistic.
    p=(1+np.count_nonzero(np.abs(draws-point)>=abs(point)))/5001
    return {'improvement':float(point),'ci_low':float(lo),'ci_high':float(hi),'p_raw':float(p),'block_days':block,'replicates':5000}


def holm(rows):
    order=sorted(range(len(rows)),key=lambda i:rows[i]['p_raw']);last=0
    for k,i in enumerate(order):
        last=max(last,min(1.,rows[i]['p_raw']*(len(rows)-k)));rows[i]['p_holm']=last


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',action='store_true');parser.add_argument('--output-root',type=Path);a=parser.parse_args()
    project=Path(__file__).resolve().parent.parent;root=project/'artifacts/research_v3_author'/VERSION
    out=a.output_root or project/'output/行业核心实验'/('M1首窗口' if a.pilot else '全量结果');out.mkdir(parents=True,exist_ok=True)
    profile=pl.read_csv(root/'classification.csv').filter('industry_core_member');members=profile['ts_code'].sort().to_list()
    calendar_path=project/'artifacts/research_v3_author/reference/trading_calendar.parquet'
    calendar=pl.read_parquet(calendar_path).filter('is_observed_market_day')['trade_date'].to_list()
    expected_by_task={}
    freeze_metadata=json.loads((root/'freeze.json').read_text())
    classification_path=root/'classification.csv'
    if digest(classification_path)!=freeze_metadata['output_hashes'][str(classification_path)]:raise ValueError('changed frozen classification')
    hashes={str(calendar_path):digest(calendar_path),str(classification_path):digest(classification_path),str(root/'freeze.json'):digest(root/'freeze.json')};summaries=[];comparisons=[];stocks=[];window_rows=[];group_rows=[];contrast_rows=[];tail_rows=[];leave_rows=[];bridges=[];cards=[]
    def load(task,model,scheme,seed=42):
        job=root/f'runs/task={task}/model={model}/scheme={scheme}/seed={seed}'
        path=job/('window=0/predictions.parquet' if a.pilot else 'predictions.parquet')
        if not path.exists():raise ValueError(f'missing required predictions {path}')
        run=json.loads((job/'run.json').read_text())
        if not a.pilot and run['status']!='complete':raise ValueError(f'incomplete run {job}')
        hashes[str(path)]=digest(path)
        f=pl.read_parquet(path);assert_predictions([f]);f=add_losses(f)
        if task not in expected_by_task:
            expected=[]
            reference_scheme='A' if task=='30m' else 'B'
            feature_columns=['ts_code','trade_date','target_trade_date','target_log_rv','sample_eligible']+(['session','time_block'] if task=='30m' else [])
            for code in members:
                cache=root/f'features/task={task}/scheme={reference_scheme}/stock={code}/rows.parquet'
                source_frame=pl.read_parquet(cache,columns=feature_columns)
                cache_hash=digest(cache)
                if cache_hash!=freeze_metadata['output_hashes'][str(cache)]:raise ValueError('changed frozen expected keys')
                hashes[str(cache)]=cache_hash
                for wi,w in enumerate(run['identity']['windows']):
                    if a.pilot and wi!=0: continue
                    left,right=(w[1],w[2]) if task=='30m' else (w['test_start'],w['test_end'])
                    grid=source_frame.filter((pl.col('trade_date')>=calendar[left])&pl.col('sample_eligible'))
                    if right<len(calendar):grid=grid.filter(pl.col('trade_date')<calendar[right])
                    expected.append(grid.drop('sample_eligible').with_columns(pl.lit(wi).alias('window'),pl.lit(0.).alias('prediction_log_rv')))
            expected_by_task[task]=pl.concat(expected)
        assert_predictions([f,expected_by_task[task]])
        identifier=f'{task}_{model}_{scheme}_s{seed}'
        stat=f.group_by('ts_code').agg(pl.col('qlike').mean(),pl.col('log_mse').mean())
        summaries.append({'experiment':identifier,'task':task,'model':model,'scheme':scheme,'seed':seed,'stocks':stat.height,'rows':f.height,'qlike':stat['qlike'].mean(),'log_mse':stat['log_mse'].mean(),'windows':f['window'].n_unique(),'prediction_coverage':1.})
        perstock=f.group_by('ts_code').agg(pl.col('qlike').mean(),pl.col('log_mse').mean(),pl.len().alias('rows')).with_columns(pl.lit(identifier).alias('experiment'));stocks.append(perstock)
        for code,g in f.group_by('ts_code'):
            losses=np.sort(g['qlike'].to_numpy());n=max(1,math.ceil(len(losses)*.01));total=losses.sum()
            tail_rows.append({'experiment':identifier,'ts_code':code[0],'qlike_p99':float(np.quantile(losses,.99)),'top_1pct_loss_share':float(losses[-n:].sum()/total) if total else 0.})
        windows=[json.loads(p.read_text()) for p in sorted(job.glob('window=*/complete.json'))]
        cards.append(f"## {identifier}\n\n- 问题：{ '控制市场后的行业增量及容量对照' if scheme in ['D','E'] else '基准与共同信息预测' }。\n- 输入：固定69股共享训练，通道 {run['identity']['input_channels']}；市场固定81股，行业为同静态行业其他成员的log-RV均值。\n- 处理：原冻结全样本截尾、ffill、log(RV+1e-16)，原点和目标零值资格；不删除非有限预测。\n- 模型：{model}；seed={seed}；序列长度{run['identity']['sequence_length']}，通道数{run['identity']['channels']}；OLS带截距，使用全部训练段；LSTM128/64、100轮上限、patience10、训练段归一化，最后250日验证，不refit。\n- 输出：`{path}`；检查点位于各window/checkpoints/pooled；独立复算股票等权QLIKE={stat['qlike'].mean():.9f}，log-MSE={stat['log_mse'].mean():.9f}。\n- 来源：OLS/自身与市场信息沿用原实现；LSTM为论文附录补充实现；69股统一池、行业独立通道和容量对照是本研究新增。\n- 限制：静态分类历史有效性未知，全样本选池/截尾、未来零值筛选；已查看历史测试集属于探索性评价。\n")
        detail=["\n### 逐窗口执行证据\n\n| 窗口 | 评价键 | QLIKE | 训练行 | 验证行 | 最佳轮次 | 秒 | 峰值GiB | 重载最大误差 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for measured in windows:
            wi=measured['window']
            if a.pilot and wi!=0: continue
            window_root=job/f'window={wi}'
            meta=json.loads((window_root/'models.json').read_text())
            audit=meta['training']
            window_frame=f.filter(pl.col('window')==wi)
            qlike=window_frame.group_by('ts_code').agg(pl.col('qlike').mean())['qlike'].mean()
            samples=json.loads((window_root/'sample_audit.json').read_text())
            train_rows=audit.get('training_rows',sum(r['retained'] for r in samples if r['split']=='train'))
            valid_rows=0 if model=='ols' else sum(r['retained'] for r in samples if r['split']=='validation')
            best=audit.get('best_epoch','不适用')
            detail.append(f"| {wi} | {window_frame.height} | {qlike:.9f} | {train_rows} | {valid_rows} | {best} | {measured['seconds']:.1f} | {measured['peak_rss_bytes']/2**30:.3f} | {meta['reload_max_abs_error']:.3g} |")
            hashes[str(window_root/'models.json')]=digest(window_root/'models.json')
            hashes[str(window_root/'complete.json')]=digest(window_root/'complete.json')
        detail.append("\n- 结论：该方案的绝对损失只能说明自身表现；信息增量以同键配对比较为准，见paired_comparisons.csv及REPORT.md。最佳轮次从0计数，验证损失为标准化log目标MSE，不是原尺度QLIKE。每股训练/验证/测试资格与排除笔数见对应window/sample_audit.json；OLS审计中train/validation是时间分段标签，实际合并两段用于训练，不做验证选参；特征列、代码/配置/输入哈希与时间窗口见run.json。\n")
        cards[-1]+='\n'.join(detail)
        return f
    def compare(base,expanded,name,family='exploratory',sensitivity=False):
        assert_predictions([base,expanded]);keys=[c for c in ['trade_date','ts_code','target_trade_date','session','time_block','window'] if c in base.columns]
        b=base.sort(keys);d=expanded.sort(keys)
        paired=b.select(keys+['target_log_rv']).with_columns((b['qlike']-d['qlike']).alias('improvement'),(b['log_mse']-d['log_mse']).alias('log_mse_improvement'))
        atomic_parquet(paired,out/f'paired_{name}.parquet')
        stock=paired.group_by('ts_code').agg(pl.col('improvement').mean(),pl.col('log_mse_improvement').mean()).join(profile,on='ts_code',validate='1:1')
        stock.write_csv(out/f'stock_improvement_{name}.csv')
        for block in ([5,1,10] if sensitivity else [5]):
            result=bootstrap(paired,block);comparisons.append({'comparison':name,'family':family,'stocks':69,'rows':paired.height,'stock_improved_fraction':float((stock['improvement']>0).mean()),'median_stock_improvement':stock['improvement'].median(),'log_mse_improvement':stock['log_mse_improvement'].mean(),**result})
        for dimension in ['industry','market','liquidity_group']:
            for label,g in stock.group_by(dimension):
                codes=g['ts_code'].to_list();group_rows.append({'comparison':name,'dimension':dimension,'group':label[0],'stocks':len(codes),'median_stock_improvement':g['improvement'].median(),'stock_improved_fraction':float((g['improvement']>0).mean()),**bootstrap(paired.filter(pl.col('ts_code').is_in(codes)))})
        daily_contrast=paired.group_by('trade_date','ts_code').agg(pl.col('improvement').sum().alias('lstm_market_increment__qlike__sum'),pl.len().alias('n'))
        contrast_rows.append(bootstrap_exploratory_contrasts(daily_contrast,profile,5000).with_columns(pl.lit(name).alias('comparison'),pl.lit('exploratory').alias('family')))
        for wi,w in paired.group_by('window'):
            mean=w.group_by('ts_code').agg(pl.col('improvement').mean())['improvement'].mean();window_rows.append({'comparison':name,'window':wi[0],'improvement':mean})
        for dimension in ['ts_code','industry']:
            for label in stock[dimension].unique().sort():
                remaining=stock.filter(pl.col(dimension)!=label)
                leave_rows.append({'comparison':name,'dimension':dimension,'left_out':label,'stocks':remaining.height,'improvement':remaining['improvement'].mean()})
        return paired
    for model in ['ols','lstm']:
        schemes=list('ABCD') if model=='ols' else (list('ABCDE') if not a.pilot else ['B','D','E'])
        frames={s:load('30m',model,s) for s in schemes}
        assert_predictions(list(frames.values()))
        compare(frames['B'],frames['D'],f'30m_{model}_B_D_s42','30m_primary',True)
        for b,d in [('A','B'),('A','C'),('A','D'),('B','E'),('E','D')]:
            if b in frames and d in frames:compare(frames[b],frames[d],f'30m_{model}_{b}_{d}_s42')
        # Old model trained on81, evaluated on precisely the69 new evaluation keys.
        manifest=json.loads((project/'artifacts/research_v3_author/reports_current/horizon=30/manifest.json').read_text())
        hits=[Path(p) for p in manifest['input_hashes'] if f'model={model}/scheme=augmented/' in p and p.endswith('/predictions.parquet')]
        if len(hits)!=1:raise ValueError('ambiguous old model reference')
        oldpath=hits[0]
        if digest(oldpath)!=manifest['input_hashes'][str(oldpath)]:raise ValueError('changed old reference')
        hashes[str(oldpath)]=digest(oldpath)
        old=pl.read_parquet(oldpath).filter(pl.col('ts_code').is_in(members))
        if a.pilot:old=old.filter(pl.col('window')==0)
        old=add_losses(old);assert_predictions([old,frames['B']])
        oldstat=old.group_by('ts_code').agg(pl.col('qlike').mean(),pl.col('log_mse').mean())
        bridges.append({'model':model,'trained_members':81,'evaluated_members':69,'qlike':oldstat['qlike'].mean(),'log_mse':oldstat['log_mse'].mean(),'rows':old.height,'meaning':'training-member reference, not pure added-variable effect'})
    if not a.pilot:
        tasks={task:{s:load(task,'lstm',s) for s in ['B','D','E']} for task in ['daily2daily','intraday60m2daily']}
        for task,frames in tasks.items():
            compare(frames['B'],frames['D'],f'{task}_B_D','nextday_primary',True)
            compare(frames['B'],frames['E'],f'{task}_B_E')
            compare(frames['E'],frames['D'],f'{task}_E_D')
        for scheme in ['B','D']:compare(tasks['daily2daily'][scheme],tasks['intraday60m2daily'][scheme],f'resolution_{scheme}','nextday_primary')
    for family in ['30m_primary','nextday_primary']:holm([r for r in comparisons if r['family']==family and r['block_days']==5])
    pl.DataFrame(summaries).write_csv(out/'model_summary.csv');pl.DataFrame(comparisons).write_csv(out/'paired_comparisons.csv');pl.concat(stocks).write_csv(out/'stock_losses.csv');pl.DataFrame(group_rows).write_csv(out/'group_effects.csv');pl.concat(contrast_rows).write_csv(out/'group_contrasts.csv');pl.DataFrame(window_rows).write_csv(out/'window_consistency.csv');pl.DataFrame(tail_rows).write_csv(out/'tail_losses.csv');pl.DataFrame(leave_rows).write_csv(out/'leave_one_sensitivity.csv');pl.DataFrame(bridges).write_csv(out/'old81_reference_on69.csv')
    (out/'实验卡片.md').write_text('# 实验卡片\n\n'+ '\n'.join(cards))
    plt.rcParams['font.family']='PingFang SC';plt.rcParams['axes.unicode_minus']=False
    primary=[r for r in comparisons if r['block_days']==5 and r['family'] in ['30m_primary','nextday_primary']]
    fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(primary));y=np.array([r['improvement'] for r in primary]);lo=np.array([r['ci_low'] for r in primary]);hi=np.array([r['ci_high'] for r in primary]);ax.errorbar(x,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],fmt='o',capsize=4);ax.axhline(0,color='gray');ax.set_xticks(x,[r['comparison'] for r in primary],rotation=25,ha='right');ax.set_ylabel('基准−扩展：股票等权QLIKE改善');fig.tight_layout();fig.savefig(out/'main_effects.png',dpi=180);fig.savefig(out/'main_effects.pdf');plt.close(fig)
    stock_plot=pl.read_csv(out/'stock_improvement_30m_lstm_B_D_s42.csv').sort('improvement')
    fig,ax=plt.subplots(figsize=(11,4.5));v=stock_plot['improvement'].to_numpy();ax.bar(np.arange(len(v)),v,color=np.where(v>=0,'#045073','#B56838'));ax.axhline(0,color='gray',linewidth=1);ax.set_xlabel('69只股票按改善排序');ax.set_ylabel('B−D：股票平均QLIKE改善');fig.tight_layout();fig.savefig(out/'stock_coverage.png',dpi=180);fig.savefig(out/'stock_coverage.pdf');plt.close(fig)
    industry=pl.DataFrame(group_rows).filter((pl.col('comparison')=='30m_lstm_B_D_s42')&(pl.col('dimension')=='industry')).sort('improvement')
    fig,ax=plt.subplots(figsize=(8,6));y=np.arange(industry.height)
    for index,r in enumerate(industry.iter_rows(named=True)):
        ax.hlines(index,r['ci_low'],r['ci_high'],color='#045073');ax.plot(r['improvement'],index,'o',color='#045073')
    ax.set_yticks(y,[f"{r['group']} (n={r['stocks']})" for r in industry.iter_rows(named=True)]);ax.axvline(0,color='gray',linewidth=1);ax.set_xlabel('探索性行业改善及5日块95%区间');fig.tight_layout();fig.savefig(out/'industry_consistency.png',dpi=180);fig.savefig(out/'industry_consistency.pdf');plt.close(fig)
    chosen=[r['comparison'] for r in comparisons if r['block_days']==5 and r['family'] in ['30m_primary']]
    dated=pl.DataFrame(window_rows);window_ids=sorted(dated['window'].unique().to_list())
    matrix=np.array([[dated.filter((pl.col('comparison')==c)&(pl.col('window')==w))['improvement'][0] for w in window_ids] for c in chosen])
    fig,ax=plt.subplots(figsize=(9,3.6));limit=max(float(np.abs(matrix).max()),1e-12);mesh=ax.imshow(matrix,cmap='RdBu',vmin=-limit,vmax=limit,aspect='auto');ax.set_xticks(range(len(window_ids)),[f'窗口{w}' for w in window_ids]);ax.set_yticks(range(len(chosen)),chosen);fig.colorbar(mesh,ax=ax,label='股票等权QLIKE改善');fig.tight_layout();fig.savefig(out/'window_consistency.png',dpi=180);fig.savefig(out/'window_consistency.pdf');plt.close(fig)
    (out/'REPORT.md').write_text('# '+('首窗口试产' if a.pilot else '五窗口行业核心与次日验证')+'\n\n本表为原冻结协议、静态分类下的探索性评价。正值表示改善；检验不要求显著。\n\n'+ '\n'.join(f"- {r['comparison']}：改善 {r['improvement']:.6f}，95%区间 [{r['ci_low']:.6f}, {r['ci_high']:.6f}]，改善股票占比 {r['stock_improved_fraction']:.1%}。" for r in primary)+'\n\n区间按5日同步循环日期块、5000次重采样；逐股重新累计损失和笔数，再股票等权。p值采用同统计量的零假设中心化双侧bootstrap检验，主比较族分别Holm校正。全部预定模型仅使用seed42；按用户要求取消额外种子实验，已生成的额外种子记录仅保留追溯，不纳入本报告。1/10日块单独保存。无DM与主表权重混用。\n\n完整逐键损失、逐股损失、行业/板块/流动性区间、窗口方向、尾部贡献和留一诊断见同目录CSV/Parquet。旧81训练模型限制到同69评价键，保存在参照表中，不能解释为行业变量净效应。\n')
    atomic_json({'status':'passed','pilot':a.pilot,'input_hashes':{**hashes,**{str(p):digest(p) for p in [Path(__file__).resolve(),project/'scripts/report_fixed81_sample_heterogeneity.py',project/'src/intraday_volatility/evaluation.py',project/'src/intraday_volatility/industry_core.py']}},'stock_equal':True,'primary_seed':42,'bootstrap_p':'null-centered two-sided; plus-one correction','output_hashes':{str(p):digest(p) for p in out.glob('*') if p.is_file() and p.name!='validation.json'}},out/'validation.json')
    print({'status':'report_complete','root':str(out)},flush=True)
if __name__=='__main__':main()
