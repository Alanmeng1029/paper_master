"""Independent per-stock lag construction, dummy normal equations and prediction replay."""
from slot_ols import setup,ld,SCHEMES,MODELS
from prepare import WORK,OUT,read,pd,atomic_json
from intraday_volatility.postdefense_cluster import lag_matrix
import numpy as np
import polars as pl
setup()
checks=[]
for h in (30,60):
    for w in range(5):
        root=WORK/'ols'/str(h)
        p=ld.get_panel(h,w,69)
        beta=np.load(root/f'{w}.npy')
        diff=pl.read_parquet(root/f'{w}.parquet')
        check=read(root/f'{w}.json')
        assert pd.digest(root/f'{w}.parquet')==check["sha"]
        slots=p.keys['slot'].to_numpy()
        observed=p.channels['own']
        zero=ld.raw_panel(h)[0]['zero'][:,ld.raw_panel(h)[2]['industry_core_member'].to_numpy()]
        start,end,last=p.audit["window"]
        i=np.arange(start*p.bins,min(len(slots)-1,last*p.bins))
        j0=20*p.bins-1
        sums=np.zeros_like(beta)
        count=0
        ntest=0
        maxerr=0.
        for j,code in enumerate(p.codes):
            valid=i[~zero[i,j]&~zero[i+1,j]]
            train=valid[valid<end*p.bins]
            test=valid[valid>=end*p.bins]
            z=np.column_stack([p.channels[k][:,j] for k in ('own','market','industry','cluster')])
            features=lag_matrix(z,h)
            block=diff.filter(pl.col('ts_code')==code)
            assert block.height==len(test)
            np.testing.assert_array_equal(block['target_log_rv'].to_numpy(),observed[test+1,j])
            for idx,fit in [(train,True),(test,False)]:
                dummy=(slots[idx+1,None]==np.arange(1,p.bins)).astype(float)
                x=np.column_stack((np.ones(len(idx)),features[idx-j0]+10,dummy))
                pred=x@beta-10
                if fit:
                    sums+=x.T@(observed[idx+1,j,None]-pred)
                    count+=len(idx)
                else:
                    ntest+=len(idx)
                    maxerr=max(maxerr,abs(block.select(MODELS).to_numpy()-pred).max())
        assert count==check["train"] and ntest==check["test"] and maxerr<1e-9
        for key,fields in SCHEMES.items():
            for suffix in ('','_slot'):
                name=key+suffix
                a=MODELS.index(name)
                mask=np.r_[True,np.tile(np.isin(np.arange(4),fields),20*p.bins),np.full(p.bins-1,bool(suffix))]
                assert np.all(beta[~mask,a]==0)
                error=float(abs(sums[mask,a]).max()/count)
                assert error<1e-8
                checks.append(dict(minutes=h,window=w,model=name,n_train=count,n_test=ntest,score_residual=error,forecast_error=maxerr,condition=check['condition'][name]))
        print(h,w,maxerr,flush=True)
pl.DataFrame(checks).write_csv(OUT/'ols_audit.csv')
atomic_json(dict(status='passed',fits=len(checks),max_score_residual=max(t['score_residual'] for t in checks),max_forecast_error=max(t['forecast_error'] for t in checks)),OUT/'ols_audit.json')
