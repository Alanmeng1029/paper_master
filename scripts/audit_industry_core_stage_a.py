"""Reproduce selection flow and independently recompute existing 81-stock effects."""
from pathlib import Path
import numpy as np
import polars as pl
from intraday_volatility.industry_core import VERSION,digest
from intraday_volatility.io import atomic_json
from report_fixed81_sample_heterogeneity import manifest_prediction_paths,read_predictions,COMPARISONS


def main():
    project=Path(__file__).resolve().parent.parent;root=project/'artifacts/research_v3_author';version=root/VERSION;out=project/'output/行业核心实验'
    out.mkdir(exist_ok=True)
    paths=manifest_prediction_paths(root);frame=read_predictions(paths)
    columns=[f'{name}__{loss}' for name in COMPARISONS for loss in ['qlike','log_mse']]
    actual=frame.group_by('ts_code').agg(pl.col(columns).mean()).sort('ts_code')
    stored=pl.read_csv(version/'stage_a/stock_paired_improvement.csv').sort('ts_code')
    np.testing.assert_allclose(actual.select(columns).to_numpy(),stored.select(columns).to_numpy(),rtol=1e-12,atol=1e-12)
    atomic_json({'status':'passed','rows':frame.height,'stocks':81,'max_abs_error':float(np.max(np.abs(actual.select(columns).to_numpy()-stored.select(columns).to_numpy()))),'input_hashes':{str(p):digest(p) for p in paths.values()},'comparisons':COMPARISONS,'source_hash':digest(Path(__file__))},out/'阶段A复算验收.json')
    profile=pl.read_csv(version/'classification.csv');core=profile.filter('industry_core_member');candidates=pl.read_csv(version/'stage_a/top100_selection.csv')
    candidates=candidates.with_columns(pl.col('ts_code').is_in(profile['ts_code']).alias('fixed81_member'),pl.col('ts_code').is_in(core['ts_code']).alias('industry69_member'))
    candidates.write_csv(out/'100至81至69成员追踪.csv')
    rows=[]
    for label,f in [('100候选',candidates),('81固定样本',profile),('69行业样本',core)]:
        rows.append({'stage':label,'stocks':f.height,'industries':f['industry'].n_unique(),'main_board':f.filter(pl.col('market')=='主板').height,'chinext':f.filter(pl.col('market')=='创业板').height,'science_board':f.filter(pl.col('market')=='科创板').height})
    pl.DataFrame(rows).write_csv(out/'样本构成.csv')
    atomic_json({'status':'passed','input_hashes':{str(p):digest(p) for p in [version/'stage_a/top100_selection.csv',version/'classification.csv']},'source_hash':digest(Path(__file__)), '100':candidates.height,'81':profile.height,'69':core.height},out/'样本追踪验收.json')
    print({'stage':'A','status':'passed','rows':frame.height,'stocks':81})
if __name__=='__main__':main()
