"""Replay the old reference window as an acceptance test, then extend to windows 3 and 4."""
from pathlib import Path
import numpy as np
import polars as pl
from prepare import pd, read, BASE, SOURCE, WORK, OUT, atomic_json
from intraday_volatility import postdefense_unseen as p6
from intraday_volatility.postdefense_train import checked_predictions
from intraday_volatility.linkage_report import aggregate,compare
from report_industry_existing_robustness import holm_adjust

def execute():
    p6.BASE=BASE
    previous=SOURCE/'postdefense_v1'
    original=BASE/'postdefense_v1/unseen/window=2'
    marker=read(original/'complete.json')
    assert marker['freeze_hash']==pd.digest(previous/'freeze.json')
    pd.verify_hashes({str(BASE/Path(k).relative_to(SOURCE)):v for k,v in marker['source_hashes'].items()})
    root=WORK/'p6'
    payload=read(previous/'freeze.json')
    payload['reference_freeze']=marker['freeze_hash']
    payload['hashes']={str(f):pd.digest(f) for f in pd.source_paths()}
    payload['hashes'].update(read(WORK/'inventory.json')['hashes'])
    if (root/'freeze.json').exists():
        assert read(root/'freeze.json')==payload
    else:atomic_json(payload,root/'freeze.json')
    p6.run(root,full=False,resume=True)
    names=pl.read_csv(previous/'unseen/window=2/summary.csv')['model'].to_list()
    def path(w,m):return root/f'unseen/window={w}/{m}.parquet'
    errors={}
    for name in names:
        prior=checked_predictions(pl.read_parquet(original/f'{name}.parquet'))
        current=checked_predictions(pl.read_parquet(path(2,name)),prior)
        assert prior.height==31903
        err=abs(prior['prediction_log_rv']-current['prediction_log_rv']).max()
        errors[name]=err
        assert err<1e-6,(name,err)
    print("window 2 match",errors,flush=True)
    p6.run(root,full=True,resume=True)
    metrics={}; bystock=[];summary=[];results=[]
    for name in names:
        frames=[]
        for w in (2,3,4):
            folder=path(w,name).parent
            md=read(folder/'complete.json')
            assert md['status']=='passed' and md['independent_ols_fits']==16
            pd.verify_hashes({str(folder/k):v for k,v in md['hashes'].items()})
            ref=pl.read_parquet(path(w,'ols_unseen'))
            f=checked_predictions(pl.read_parquet(path(w,name)),ref)
            assert f['window'].unique().to_list()==[w] and f['ts_code'].n_unique()==16
            frames.append(f)
        metrics[name]=aggregate(frames)
        allrows=pl.concat(frames)
        for w,f in zip(['2','3','4','all'],[*frames,allrows]):
            g=f.group_by('ts_code').agg(pl.col('qlike','log_mse').mean(),pl.len().alias('rows')).sort('ts_code')
            bystock.extend(dict(model=name,window=w,**r) for r in g.to_dicts())
            summary.append(dict(model=name,window=w,stocks=g.height,rows=f.height,first_origin=f['trade_date'].min(),last_target=f['target_trade_date'].max(),qlike=g['qlike'].mean(),log_mse=g['log_mse'].mean(),median_stock_qlike=g['qlike'].median()))
    for a,b in [('ols_unseen','lstm_universal'),('ols_unseen','lstm_augmented'),('lstm_universal','lstm_augmented'),('ols_unseen','ols_universal'),('ols_universal','ols_augmented'),('mlp_universal','lstm_universal'),('mlp_augmented','lstm_augmented')]:
        results.extend(compare(metrics[a],metrics[b],dict(baseline=a,candidate=b)))
    holm_adjust([r for r in results if r['metric']=='qlike' and r['block_days']==5])
    for n,d in [('summary',summary),('stocks',bystock),('comparisons',results)]:
        pl.DataFrame(d,infer_schema_length=None).write_csv(OUT/f'unseen_{n}.csv')
    atomic_json(dict(window2_max_abs_error=errors,windows=[2,3,4],freeze=pd.digest(root/'freeze.json'),status='passed'),OUT/'unseen_audit.json')
if __name__=='__main__':execute()
