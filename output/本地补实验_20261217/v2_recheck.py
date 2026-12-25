"""Local execution of the existing MODE=v2 report on downloaded files, no fitting."""
from slot_ols import setup
from prepare import pd, V2, WORK, OUT, OLD, read, atomic_json
from intraday_volatility.linkage_report import report
import polars as pl
import numpy as np

def execute():
    setup()
    inv=[]
    for h in [30,60]:
        for model in ['ols','xgboost','lstm']:
            for scheme in ['B','I','K','IK']:
                for w in range(5):
                    d=V2/'runs'/pd.job_name(dict(horizon=h,window=w,model=model,scheme=scheme,pool=69))
                    md=read(d/'complete.json')
                    assert md['identity']['input_validation_hash']==pd.digest(V2/'input_validation.json')
                    assert md['hashes']['predictions.parquet']==pd.digest(d/'predictions.parquet')
                    inv.append(dict(h=h,model=model,scheme=scheme,window=w,rows=md['rows'],sha256=md['hashes']['predictions.parquet']))
    pl.DataFrame(inv).write_csv(OUT/'v2_inventory.csv')
    report(OUT,'local_recheck_20261217',V2)
    path=OUT/'v2_recheck'
    checks=read(path/'validation.json')
    assert checks['primary_tests']==30 and checks['complete_series']==24
    old=pl.read_csv(OLD/'reports/per_stock.csv').filter((pl.col('pool')==69)&pl.col('model').is_in(['ols','xgboost','lstm'])).with_columns(pl.concat_str(['model','scheme'],separator='_').alias('arm'))
    new=pl.read_csv(path/'per_stock.csv')
    keys=['arm','horizon','ts_code']
    joined=old.join(new,on=keys,validate='1:1')
    assert joined.height==old.height==new.height==24*69
    diff=max(abs(joined[m]-joined[m+'_right']).max() for m in ['qlike','log_mse'])
    assert diff<1e-11
    atomic_json(dict(files=len(inv),stock_results=joined.height,max_diff=diff),path/'reconciliation.json')
    print('verified',diff)
if __name__=='__main__':execute()
