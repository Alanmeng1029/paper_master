"""Assess early runtime change without refitting or combining mismatched predictions."""
import numpy as np
import polars as pl
from prepare import WORK,OUT,read,pd
from slot_ols import setup,ld
from intraday_volatility.linkage_report import aggregate,compare
from intraday_volatility.postdefense_train import checked_predictions
from report_industry_existing_robustness import holm_adjust
def execute():
    setup()
    inputs=WORK/"linkage30"
    prev=OUT.parent/"实验进度核对_20261217"
    summary=pl.read_csv(prev/'summary.csv')
    scores=pl.read_csv(prev/'primary.csv')
    inventory=[];frames={}
    for w in range(5):
        ref=ld.get_panel(30,w,69).reference()
        for name in ('LB','GB','MB','MCplus','MIK'):
            d=inputs/name/str(w)
            marker=read(d/'complete.json')
            assert marker['identity'][1:]==[30,w,name,42] and marker['status']=='passed'
            sha=pd.digest(d/'predictions.parquet')
            recorded=marker['hashes']['predictions.parquet']
            assert recorded in [sha,'skipped']
            f=checked_predictions(pl.read_parquet(d/'predictions.parquet'),ref)
            assert marker['rows']==f.height
            old=summary.filter((pl.col('horizon')==30)&(pl.col('arm')==name))[f'w{w}_qlike'].item()
            error=abs(f.group_by('ts_code').agg(pl.col('qlike').mean())['qlike'].mean()-old)
            assert error<1e-10
            inventory.append(dict(arm=name,window=w,rows=f.height,version=marker['identity'][0],old_hash_verified=recorded==sha,local_sha256=sha,score_error=error))
            frames.setdefault(name,[]).append(f)
    rows=[]
    for first in (0,1):
        stats={name:aggregate(v[first:]) for name,v in frames.items()}
        pairs=[('MCplus','MIK'),('MB','MIK'),('LB','MIK'),('GB','MB'),('MB','MCplus')]
        tests=[]
        for a,b in pairs:
            for r in compare(stats[a],stats[b],dict(first_window=first,baseline=a,candidate=b)):
                if r['metric']!='qlike' or r['block_days']!=5:continue
                if first==0:
                    old=scores.filter((pl.col('horizon')==30)&(pl.col('baseline')==a)&(pl.col('candidate')==b))
                    for k in ['improvement','ci_low','ci_high','p_raw']:
                        assert abs(old[k].item()-r[k])<1e-10,(a,b,k)
                tests.append(r)
        holm_adjust(tests)
        for r in tests:r["planned_family_size"]=len(tests)
        rows.extend(tests)
    pl.DataFrame(rows).write_csv(OUT/'version_sensitivity.csv')
    pl.DataFrame(inventory).write_csv(OUT/'version_inventory.csv')
if __name__=='__main__':execute()
