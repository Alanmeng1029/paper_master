"""Version-bound common-sample report for completed fixed81 intraday runs.

Partial candidate sets are explicitly labeled; this never certifies the whole paper.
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
    for folder in folders:
        for run in sorted((args.root/folder/f'horizon={horizon}').glob('model=*/scheme=*')):
            if not (run/'validation.json').is_file() or not (run/'manifest.json').is_file(): continue
            manifest=json.loads((run/'manifest.json').read_text()); validation=json.loads((run/'validation.json').read_text())
            if manifest['bounded'] or manifest['fixed_members']!=81 or manifest.get('zero_rv_policy')!='origin-and-target':
                raise ValueError(f'not a completed comparable baseline: {run}')
            name=f"{manifest['model']}_{manifest['scheme']}"
            if name in frames: raise ValueError(f'duplicate candidate {name}; select one explicit protocol')
            frame=pl.read_parquet(run/'predictions.parquet')
            if frame.height!=validation['rows'] or frame['ts_code'].n_unique()!=81: raise ValueError('validation count mismatch')
            if validation['zero_rv_policy']!='origin-and-target': raise ValueError('mixed sample policy')
            target=frame.select(keys+['target_trade_date','target_log_rv']).sort(keys)
            if targets is None: targets=target
            elif not targets.equals(target): raise ValueError('common keys, target date or native labels differ')
            frame=add_losses(frame)
            record=stock_equal_summary(frame,groups=[]).row(0,named=True)
            np.testing.assert_allclose(record['qlike'],validation['stock_equal_qlike'],rtol=1e-12,atol=1e-14)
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
    metadata={'candidate_set':names,'partial_paper_matrix':True,'alignment':alignment,
        'summary_weighting':'mean over time within stock, then equal stock weights',
        'dm':f'Appendix C cross-sectional loss mean per {horizon}-minute origin; Bartlett HAC {5*bins} bins (5 trading days) primary, {bins}/{10*bins} sensitivity; unadjusted pairwise pvalues',
        'mcs':'daily loss: within-stock/day mean then equal available-stock mean; range statistic, circular blocks of 5 days, 5000 draws, seed42, size0.05',
        'unspecified_paper_choices':'HAC bandwidth, temporal aggregation details and bootstrap settings explicitly chosen for A-share evaluation; no author public test script',
        'limitations':['full-sample clipping','full-history fixed universe selection','conditional on nonzero origin and target RV','incomplete paper model set'],
        'input_hashes':inputs,'evaluator_hash':hashlib.sha256(Path('src/intraday_volatility/evaluation.py').read_bytes()).hexdigest(),
        'script_hash':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    atomic_json(sorted(summary,key=lambda r:r['qlike']),output/'summary.json')
    atomic_json(dm,output/'dm.json'); atomic_json(mcs,output/'mcs.json'); atomic_json(metadata,output/'manifest.json')
    atomic_parquet(day,output/'common_daily_losses.parquet')
    text=[f'# 固定81、{horizon}分钟：当前已验收候选比较','',
        '这是当前已完成候选的阶段报告，不是全套论文实验的最终结论。','',
        f'共同样本：{aligned.height}条；81只股票；各模型原始键、目标日期和原生标签完全一致。','',
        '| 候选 | 股票等权QLIKE | 股票等权log MSE |','|---|---:|---:|']
    for r in sorted(summary,key=lambda r:r['qlike']): text.append(f"| {r['candidate']} | {r['qlike']:.6f} | {r['log_mse']:.6f} |")
    text.extend(['','## 条件性统计检验','',
        '当前候选集合的5% MCS保留：'+', '.join(mcs['included'])+'。',
        '该集合会随待完成模型加入而变化，不能当作最终赢家声明。',
        f'DM使用每个{horizon}分钟时点的截面平均损失差；主HAC带宽{5*bins}个bin（5日），{bins}/{10*bins}作敏感性。',
        'DM文件中的双侧p值未经多重比较修正，负统计量有利于left。',
        'MCS采用日内先平均、再股票等权的每日损失；循环5日块、5000次、seed42。',
        '这些未由公开作者代码锁定的推断细节是明确的A股评估适配。','',
        '## 限制','',
        '保留全样本截尾、全历史固定池选择；仅评价当前及目标RV非零的条件样本。',
        '股票缺失比例不同时，全期股票等权汇总与逐时点截面均值检验的权重不完全相同。',
        'MLP/LSTM/XGBoost及其它频率、日内到日度、共同性等是否完成，应另外查验对应产物。'])
    (output/'REPORT.md').write_text('\n'.join(text)+'\n')
    print(json.dumps({'candidates':names,'common_rows':aligned.height,'mcs_included':mcs['included'],'report':str(output/'REPORT.md')}))


if __name__=='__main__': main()
