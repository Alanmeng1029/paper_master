"""Independent check of the saved panel, sensitivity by test window and across seeds."""
from prepare import *
import csv,os
os.chdir(here)
os.environ.setdefault("POLARS_MAX_THREADS","4")
import numpy as np,polars as pl
import statsmodels.api as sm
from analyze import names,keys,metrics,pairs,writecsv,same,slots
def table(directory,n):return list(csv.DictReader((directory/(n+'.csv')).open(encoding='utf-8-sig')))
def verify(directory,seeds):
 audit=table(directory,'run_audit')
 results=table(directory,'scores')
 tests=table(directory,'paired')
 expected=5*len(seeds)
 assert len(audit)==expected and len(table(directory,'windows_audit'))==expected*5
 panels=[]
 for row in audit:
  df=pl.read_parquet(P(row["path"])/"predictions.parquet").select(keys+["target_log_rv","prediction_log_rv"]).sort(keys)
  if panels:assert df.select(keys+['target_log_rv']).equals(panels[0].select(keys+['target_log_rv']))
  panels.append(df.rename({"prediction_log_rv":'s'+row['seed']+'_'+row['arm']}))
 panel=pl.concat([panels[0]]+[p.select(p.columns[-1]) for p in panels[1:]],how="horizontal")
 panel.write_parquet(directory/'matched_panel.parquet',compression='zstd')
 n=panel.height;assert n==87388
 t=panel['target_log_rv'].to_numpy()
 dates,di=np.unique(panel['trade_date'].to_numpy(),return_inverse=True)
 stocks,si=np.unique(panel['ts_code'].to_numpy(),return_inverse=True)
 wi=panel['window'].to_numpy()
 assert len(dates)==1080 and len(stocks)==81
 def means(vals,i):return np.bincount(i,weights=vals)/np.bincount(i)
 def stockeq(vals,mask):return float(means(vals[mask],si[mask]).mean())
 summaries=list(map(str,seeds))+(['mean','ensemble'] if len(seeds)>1 else [])
 loss={};byday={};byasset={};win=[]
 for a in names:
  pp=np.array([panel[f's{s}_{a}'].to_numpy()for s in seeds])
  if len(seeds)>1:pp=np.vstack([pp,np.log(np.exp(pp).mean(axis=0))])
  for k,m in enumerate(metrics):
   x=t-pp
   z=np.exp(x)-1-x if m=='qlike' else x*x
   if len(seeds)>1:z=np.vstack([z[:-1],z[:-1].mean(axis=0),z[-1]])
   for r,value in zip(summaries,z,strict=True):
    loss[r,m,a]=value
    byday[r,m,a]=means(value,di)
    byasset[r,m,a]=means(value,si)
    tab=next(e for e in results if e['arm']==a and e['summary']==r)
    same(byasset[r,m,a].mean(),float(tab[m]))
 daily=pl.read_parquet(directory/'daily.parquet')
 for r in summaries:
  obs=daily.filter(pl.col('summary')==r).sort('trade_date')
  assert np.array_equal(obs['trade_date'].to_numpy(),dates)
  for m in metrics:
   for a in names:same(byday[r,m,a],obs[f'{a}__{m}'].to_numpy())
   part=[e for e in tests if e['summary']==r and e['metric']==m]
   assert len(part)==10
   for e in part:
    x,y=e['left'],e['right']; d=byday[r,m,x]-byday[r,m,y]
    model=sm.OLS(d,np.ones((len(d),1))).fit(cov_type='HAC',cov_kwds={'maxlags':5,'use_correction':False},use_t=False)
    same(model.params[0],float(e['day_equal']))
    same(model.pvalues[0],float(e['p']))
    same(model.tvalues[0],float(e['dm']),atol=1e-9)
    sv=byasset[r,m,x]-byasset[r,m,y]
    same(float(e['stock_equal']),sv.mean());assert int(e['positive_stocks'])==(sv>0).sum()
    if r in ['42','mean','ensemble'] and m=='qlike':
     for w in range(5):
      idx=wi==w
      vv=loss[r,m,x]-loss[r,m,y]
      inc=stockeq(vv,idx);exc=stockeq(vv,~idx)
      dt=panel['trade_date'].to_numpy()[idx]
      win.append(dict(summary=r,left=x,right=y,window=w+1,days=len(np.unique(dt)),first=str(dt.min()),last=str(dt.max()),rows=int(idx.sum()),within=inc,without=exc))
   prev=0.
   for i,e in enumerate(sorted(part,key=lambda v:float(v['p']))):
    prev=min(1.,max(prev,float(e['p'])*(10-i)));same(prev,float(e['p_holm10']))
 writecsv(directory/'window_sensitivity.csv',win)
 if len(seeds)==3:
  consistent=[]
  for x,y in pairs:
   arr=np.stack([byasset[str(s),'qlike',x]-byasset[str(s),'qlike',y] for s in seeds])
   wvals=[float(z['without']) for z in win if z['summary']=='mean' and z['left']==x and z['right']==y]
   consistent.append(dict(left=x,right=y,stocks_positive_all=int((arr>0).all(axis=0).sum()),stocks_negative_all=int((arr<0).all(axis=0).sum()),positive_each_seed=int((arr.mean(axis=1)>0).sum()),stock_median=float(np.median(arr.mean(axis=0))),omitted_min=min(wvals),omitted_max=max(wvals)))
  writecsv(directory/'stability.csv',consistent)
 print('Validated',len(audit),'models, rows each',n,'dates',len(dates),'paired tests',len(tests))
if __name__=='__main__':
 quick='--p0'in sys.argv
 verify(here/('p0'if quick else 'results'),[42]if quick else [42,43,44])
