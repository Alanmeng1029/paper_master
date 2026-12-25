"""69-stock next-bin OLS with and without common target-slot effects."""
import time
import numpy as np
import polars as pl
from prepare import pd,read,BASE,SOURCE,WORK,OUT,OLD,atomic_json
from intraday_volatility import linkage_data as ld
from intraday_volatility.postdefense_train import checked_predictions
from intraday_volatility.io import atomic_parquet
from intraday_volatility.postdefense_cluster import lag_matrix

SCHEMES={'A':[0],'B':[0,1],'I':[0,1,2],'K':[0,1,3],'IK':[0,1,2,3]}
MODELS=[x+s for x in SCHEMES for s in ('','_slot')]
def setup():
    pd.BASE=ld.BASE=BASE
    frozen=read(OLD/'freeze.json')
    assert pd.digest(OLD/'freeze.json')==ld.CFG['v2_sha256']
    inputs={str(BASE/k.split('artifacts/research_v3_author/')[1]):v for k,v in frozen['hashes'].items() if 'artifacts/research_v3_author/' in k}
    assert len(inputs)>=166
    pd.verify_hashes(inputs)
    return frozen

def run(h,w):
    p=ld.get_panel(h,w,69)
    bins=p.bins
    t0=time.monotonic()
    folder=WORK/'ols'/str(h)
    folder.mkdir(exist_ok=True,parents=True)
    out=folder/f'{w}.parquet'
    checkpoint=folder/f'{w}.json'
    src=pd.digest(__file__)
    if checkpoint.exists():
        audit=read(checkpoint)
        if audit["sha"]==pd.digest(out) and audit['code']==src:return
        raise ValueError("cached result changed")
    cols=['own','market','industry','cluster']
    width=20*bins
    begin=1+4*width
    D=begin+bins-1
    eye=np.eye(bins)[:,1:]
    # Shift log inputs by a constant for conditioning. Intercept included in all regressions.
    channels=np.stack([p.channels[k] for k in cols],axis=-1)
    hist=np.lib.stride_tricks.sliding_window_view(channels,width,axis=0).transpose(0,1,3,2)
    def batch(idx):
        t,j=idx.T
        if t.min()<width-1 or t.max()+1>=len(channels):raise ValueError('history or target outside grid')
        x=np.empty((len(t),D))
        x[:,0]=1
        x[:,1:begin]=hist[t-width+1,j].reshape(len(t),-1)+10
        slot=(t+1)%bins
        np.testing.assert_array_equal(slot,p.keys['slot'].to_numpy()[t+1])
        x[:,begin:]=eye[slot]
        return x
    train=np.vstack([p.splits["fit"],p.splits["val"]])
    test=p.splits['test']
    assert train[:,0].max()+1<=test[:,0].min()
    # Independent check against the existing feature constructor across sessions and dates.
    check=test[test[:,1]==0]
    x0=batch(check)
    ref=lag_matrix(channels[:,0,:],h)
    np.testing.assert_allclose(x0[:,1:begin]-10,ref[check[:,0]-width+1],atol=1e-13)
    xtx=np.zeros((D,D));xty=np.zeros(D)
    for i in range(0,len(train),4096):
        idx=train[i:i+4096]
        x=batch(idx)
        xtx+=x.T@x
        xty+=x.T@(p.targets(idx)+10)
    beta=np.zeros((D,len(MODELS)))
    conditions={}
    for s,selected in SCHEMES.items():
        base=[0]+[1+4*i+c for i in range(width) for c in selected]
        for suffix in ('','_slot'):
            inds=base+(list(range(begin,D)) if suffix else [])
            gram=xtx[np.ix_(inds,inds)]
            eig=np.linalg.eigvalsh(gram)
            if eig[0]<=eig[-1]*len(inds)*np.finfo(float).eps:raise ValueError((h,w,s,"rank deficient"))
            conditions[s+suffix]=float(np.sqrt(eig[-1]/eig[0]))
            b=np.linalg.solve(gram,xty[inds])
            np.testing.assert_allclose(gram@b,xty[inds],rtol=1e-8,atol=1e-7)
            beta[inds,MODELS.index(s+suffix)]=b
    pred=np.vstack([batch(test[i:i+8192])@beta-10 for i in range(0,len(test),8192)])
    if not np.isfinite(pred).all():raise ValueError("bad forecast")
    f=p.reference().hstack(pl.DataFrame(pred,schema=MODELS))
    atomic_parquet(f,out)
    np.save(folder/f'{w}.npy',beta)
    info=dict(code=src,sha=pd.digest(out),panel=p.audit,train=len(train),test=len(test),models=MODELS,condition=conditions,
              full_rank=True,target_slot_counts=xtx[0,begin:].tolist(),seconds=time.monotonic()-t0)
    atomic_json(info,checkpoint)
    print(h,w,len(train),len(test),round(info['seconds'],2),flush=True)
if __name__=='__main__':
    frozen=setup()
    for h in (30,60):
        assert [list(x) for x in ld.raw_panel(h)[-1]]==frozen['windows']
        for w in range(5):run(h,w)
