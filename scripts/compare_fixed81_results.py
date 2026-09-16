"""Version-bound common-sample report for completed fixed81 intraday runs.

The candidate set is frozen at the auditable runs selected for the paper.  The
10-minute next-block XGBoost cells are intentionally excluded, and Augmented
LASSO remains undefined because there is no auditable author entry point.
"""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import polars as pl

from intraday_volatility.evaluation import add_losses,align_predictions,stock_equal_summary,daily_losses,dm_test,model_confidence_set
from intraday_volatility.io import atomic_json,atomic_parquet


def add_realized_utility(frame,sharpe_ratio=.4,gamma=2.):
    error=frame['target_log_rv'].to_numpy()-frame['prediction_log_rv'].to_numpy()
    with np.errstate(over='raise',invalid='raise'):
        utility=100.*(sharpe_ratio**2/gamma*np.exp(error/2.)-sharpe_ratio**2/(2.*gamma)*np.exp(error))
    if not np.isfinite(utility).all():
        raise ValueError('nonfinite realized utility; no clipping or silent row removal permitted')
    return frame.with_columns(pl.Series('ru_percent',utility))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('artifacts/research_v3_author'))
    p.add_argument('--output',type=Path)
    p.add_argument('--horizon',type=int,choices=[10,30,60],default=30)
    args=p.parse_args()
    horizon=args.horizon; bins=240//horizon
    output=args.output or args.root/f'reports_current/horizon={horizon}'
    frames={}; summary=[]; inputs={}; targets=None
    keys=['trade_date','ts_code','session','time_block']
    folders=['experiments_fixed81_zero_filtered','experiments_fixed81_zero_filtered_mps',
             'experiments_fixed81_zero_filtered_lasso_optimized',
             'experiments_fixed81_zero_filtered_mps_assembled',
             'experiments_fixed81_zero_filtered_mps_optimized']
    runs=[]
    for folder in folders:
        runs.extend(sorted((args.root/folder/f'horizon={horizon}').glob('model=*/scheme=*')))
    modern_root=args.root/'experiments_fixed81'
    runs.extend(sorted(modern_root.glob(f'model=*/scheme=*/horizon={horizon}')))
    # LSTM tensor layout is an explicit audited protocol choice.  Runs that
    # record it in a child directory are just as formal as the legacy
    # block-layout runs stored directly at the horizon level.
    runs.extend(sorted(modern_root.glob(f'model=*/scheme=*/horizon={horizon}/layout=*')))
    for run in runs:
            if not (run/'validation.json').is_file() or not (run/'manifest.json').is_file(): continue
            manifest=json.loads((run/'manifest.json').read_text()); validation=json.loads((run/'validation.json').read_text())
            checks='; '.join(validation.get('checks',[]))
            zero_policy=manifest.get('zero_rv_policy') or validation.get('zero_rv_policy')
            if zero_policy is None and 'origin-and-target zero mask' in checks:
                zero_policy='origin-and-target'
            if manifest['bounded'] or manifest['fixed_members']!=81 or zero_policy!='origin-and-target':
                raise ValueError(f'not a completed comparable baseline: {run}')
            name=f"{manifest['model']}_{manifest['scheme']}"
            if name in frames: raise ValueError(f'duplicate candidate {name}; select one explicit protocol')
            frame=pl.read_parquet(run/'predictions.parquet')
            if frame.height!=validation['rows'] or frame['ts_code'].n_unique()!=81: raise ValueError('validation count mismatch')
            if zero_policy!='origin-and-target': raise ValueError('mixed sample policy')
            target=frame.select(keys+['target_trade_date','target_log_rv']).sort(keys)
            if targets is None: targets=target
            elif not targets.equals(target): raise ValueError('common keys, target date or native labels differ')
            frame=add_realized_utility(add_losses(frame))
            record=stock_equal_summary(frame,groups=[]).row(0,named=True)
            np.testing.assert_allclose(record['qlike'],validation['stock_equal_qlike'],rtol=1e-12,atol=1e-14)
            utility=float(frame.group_by('ts_code').agg(pl.col('ru_percent').mean())['ru_percent'].mean())
            record['ru_percent']=utility
            summary.append({'candidate':name,**record})
            frames[name]=frame
            for file in [run/'manifest.json',run/'validation.json',run/'predictions.parquet']:
                inputs[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
    names=sorted(frames)
    aligned,alignment=align_predictions(frames,keys=keys)
    day=daily_losses(aligned,names)
    time_keys=['trade_date','session','time_block']
    qlike_columns=[f'{name}__qlike' for name in names]
    intraday=aligned.group_by(time_keys).agg(pl.col(qlike_columns).mean()).sort(time_keys)
    dm=[]
    for left,right in combinations(names,2):
        difference=intraday[f'{left}__qlike'].to_numpy()-intraday[f'{right}__qlike'].to_numpy()
        for bandwidth in [bins,5*bins,10*bins]:
            result=dm_test(difference,bandwidth)
            result['timepoints']=result.pop('days')
            dm.append({'left':left,'right':right,'negative_favors':'left','primary':bandwidth==5*bins,**result})
    mcs=model_confidence_set(day.select(qlike_columns).to_numpy(),names,size=.05,reps=5000,block_size=5,seed=42)
    metadata={'candidate_set':names,'partial_paper_matrix':True,'frozen_primary_candidate_set':True,
        'intentional_omissions':['10-minute next-block XGBoost (stopped by research decision)','Augmented LASSO (no auditable author entry point)'],
        'alignment':alignment,
        'summary_weighting':'mean over time within stock, then equal stock weights',
        'dm':f'Appendix C cross-sectional loss mean per {horizon}-minute origin; Bartlett HAC {5*bins} bins (5 trading days) primary, {bins}/{10*bins} sensitivity; unadjusted pairwise pvalues',
        'mcs':'daily loss: within-stock/day mean then equal available-stock mean; range statistic, circular blocks of 5 days, 5000 draws, seed42, size0.05',
        'realized_utility':'Equation 21; SR 0.4; gamma 2; percentage of wealth; mean within stock then equal stock weights; no transaction costs',
        'unspecified_paper_choices':'HAC bandwidth, temporal aggregation details and bootstrap settings explicitly chosen for A-share evaluation; no author public test script',
        'limitations':['full-sample clipping','full-history fixed universe selection','conditional on nonzero origin and target RV','intentional departures from the full paper model matrix'],
        'input_hashes':inputs,'evaluator_hash':hashlib.sha256(Path('src/intraday_volatility/evaluation.py').read_bytes()).hexdigest(),
        'script_hash':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    atomic_json(sorted(summary,key=lambda r:r['qlike']),output/'summary.json')
    atomic_json(dm,output/'dm.json'); atomic_json(mcs,output/'mcs.json'); atomic_json(metadata,output/'manifest.json')
    atomic_parquet(day,output/'common_daily_losses.parquet')
    text=[f'# 固定81、{horizon}分钟：冻结候选比较','',
        '这是当前论文采用的冻结候选集合。10分钟下一block XGBoost已按研究决定停止测试；Augmented LASSO因无可核验作者入口而留空。','',
        f'共同样本：{aligned.height}条；81只股票；各模型原始键、目标日期和原生标签完全一致。','',
        '| 候选 | 股票等权QLIKE | 股票等权log MSE | 无交易成本RU (%) |','|---|---:|---:|---:|']
    for r in sorted(summary,key=lambda r:r['qlike']): text.append(f"| {r['candidate']} | {r['qlike']:.6f} | {r['log_mse']:.6f} | {r['ru_percent']:.6f} |")
    text.extend(['','## 条件性统计检验','',
        '冻结候选集合的5% MCS保留：'+', '.join(mcs['included'])+'。',
        'MCS只对上述冻结候选集合成立；纳入不等同于平均损失最优，需与QLIKE、log MSE和RU共同解释。',
        f'DM使用每个{horizon}分钟时点的截面平均损失差；主HAC带宽{5*bins}个bin（5日），{bins}/{10*bins}作敏感性。',
        'DM文件中的双侧p值未经多重比较修正，负统计量有利于left。',
        'MCS采用日内先平均、再股票等权的每日损失；循环5日块、5000次、seed42。',
        '这些未由公开作者代码锁定的推断细节是明确的A股评估适配。','',
        '## 限制','',
        '保留全样本截尾、全历史固定池选择；仅评价当前及目标RV非零的条件样本。',
        '股票缺失比例不同时，全期股票等权汇总与逐时点截面均值检验的权重不完全相同。',
        '本报告不把有意停止的10分钟XGBoost或无定义的Augmented LASSO视为待运行任务；其它任务见当前结果总览。'])
    (output/'REPORT.md').write_text('\n'.join(text)+'\n')
    print(json.dumps({'candidates':names,'common_rows':aligned.height,'mcs_included':mcs['included'],'report':str(output/'REPORT.md')}))


if __name__=='__main__': main()
