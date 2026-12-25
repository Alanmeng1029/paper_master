"""Collect the verified 5-arm panel. Keep stock and day estimands distinct."""
from prepare import *
import os, csv, itertools, math
os.chdir(here)
sys.path.insert(0,str(here/'src'))
os.environ.setdefault('POLARS_MAX_THREADS','4')
import polars as pl
import numpy as np
from scipy.special import logsumexp
from statsmodels.stats.multitest import multipletests
from intraday_volatility.evaluation import add_losses,align_predictions,daily_losses,dm_test,block_bootstrap_ci

names=['full','open','am2','pm','close']
origin={'full':'full','open':'drop_open60m','pm':'drop_early_afternoon60m','close':'drop_close60m'}
keys=['trade_date','target_trade_date','ts_code','window']
metrics=['qlike','log_mse']
slots=dict(zip(names,['完整模型','09:30–10:30','10:30–11:30','13:00–14:00','14:00–15:00']))
pairs=[(k,'full')for k in names[1:]]+list(itertools.combinations(names[1:],2))
frozen=root/res/'reports_current/figure12_lstm_ablation'
def writecsv(path,rows):
 with path.open('w',encoding='utf-8-sig',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def same(x,y,atol=2e-12):np.testing.assert_allclose(x,y,atol=atol,rtol=0)
def losses(frame):
 frame=add_losses(frame)
 d=(frame['target_log_rv']-frame['prediction_log_rv']).to_numpy()
 return frame.with_columns(pl.Series('ru_percent',100*(.4**2/2*np.exp(d/2)-.4**2/4*np.exp(d))))
def score(seeds,out):
 out.mkdir(exist_ok=True,parents=True)
 parent=read(here/olds['full']/'manifest.json')
 sample={}
 runs=[]; details=[];h={};vals={};aligned=None
 for s in seeds:
  for idx,k in enumerate(names):
   reused=s==42 and k in olds
   path=(here/olds[k] if reused else here/'runs'/str(s)/k)
   src=read(path/'manifest.json')
   v=read((here/'checks'/k if reused else path)/'validation.json')
   assert v['status']=='passed' and src['device']=='mps' and not src['cpu_fallback'] and not src['bounded']
   assert src['rows']==87388 and src['fixed_members']==81 and src['windows']==5 and src['seed']==s and not src['refit']
   ix=src['identity'];base=parent['identity']
   for a in ['task','scheme','members','windows','epochs','author_epochs','execution_batch_size','author_batch_size','validation_days','channels','device','cpu_fallback','python','torch']:
    assert ix[a]==base[a],(s,k,a)
   assert ix['execution_batch_size']==4096 and ix['seed']==s
   pos=[] if idx==0 else [18+idx]
   wanted=[v for i,v in enumerate(base['features']) if i//2 not in pos]
   assert src.get('dropped_sequence_positions',[])==pos and ix['features']==wanted and len(wanted)==src['sequence_length']*2
   for f,hashval in parent['inputs'].items():
    if f.endswith('.parquet') or 'nextday_fixed81/task=' in f:
     assert src['inputs'][f if reused else str(here/P(f).relative_to(root))]==hashval
   for w in range(5):
    wp=path/f'window={w}'
    m=read(wp/'models.json')['models'][0];t=m['training_audit']; c=read(wp/'complete.json')
    assert m['features']==wanted and t['architecture']['hidden']==[128,64]
    for f,expected in c['output_hashes'].items():assert sha((wp/f).read_bytes())==expected
    splits=read(wp/'sample_audit.json')
    if w not in sample:sample[w]=splits
    assert sample[w]==splits
    details.append(dict(seed=s,arm=k,window=w,train=m['training_rows'],valid=m['validation_rows'],test=c['rows'],best_epoch=t['best_epoch'],epochs=len(t['epochs']),validation_mse=t['best_validation_loss'],elapsed=c['seconds']))
   f=losses(pl.read_parquet(path/'predictions.parquet')).sort(keys)
   assert f.height==f.unique(keys[:1]+['ts_code']).height==87388
   if aligned is None:aligned=f.select(keys+['target_log_rv'])
   assert f.select(aligned.columns).equals(aligned)
   vals[str(s),k]=f
   for vfile in ['manifest.json','predictions.parquet','validation.json','window_audit.json']:
    p=path/vfile;h[str(p.relative_to(here))]=sha(p.read_bytes())
   a=f.group_by('ts_code').agg(pl.col(metrics).mean())
   same([a[m].mean()for m in metrics],[v['stock_equal_'+m]for m in metrics])
   runs.append(dict(seed=s,arm=k,slot=slots[k],source='restored' if reused else 'new',path=str(path.relative_to(here)),rows=f.height,stocks=a.height,days=f['trade_date'].n_unique(),windows=src['windows'],steps=src['sequence_length'],channels=src['channels'],epochs_cap=ix['epochs'],batch=ix['execution_batch_size'],seed_value=ix['seed'],numpy=ix['numpy'],torch=ix['torch'],seconds=src['total_window_seconds'],replay_max_error=v['max_prediction_difference'],validation=v['status']))
 assert aligned['trade_date'].n_unique()==1080 and aligned['ts_code'].n_unique()==81
 writecsv(out/'run_audit.csv',runs);writecsv(out/'windows_audit.csv',details)
 (out/'hashes.json').write_text(json.dumps(h,indent=2))
 levels=list(map(str,seeds))
 if len(seeds)>1:
  for k in names:
   ff=[vals[str(s),k]for s in seeds]
   vals['mean',k]=aligned.with_columns([pl.Series(c,np.mean([f[c].to_numpy()for f in ff],axis=0))for c in metrics+['ru_percent']])
   logs=logsumexp(np.stack([f['prediction_log_rv'].to_numpy()for f in ff]),axis=0)-np.log(len(seeds))
   vals['ensemble',k]=losses(aligned.with_columns(pl.Series('prediction_log_rv',logs)))
  levels+=['mean','ensemble']
 tab=[];tests=[];stocks=[];win=[];day=[];by={}
 for r in levels:
  fs={k:vals[r,k]for k in names}
  group,info=align_predictions(fs,keys=keys)
  assert info['common_rows']==87388 and not any(info['dropped_rows'].values())
  daily={m:daily_losses(group,names,loss=m) for m in metrics}
  dailywide=daily['qlike'].join(daily['log_mse'],on='trade_date',validate='1:1').sort('trade_date')
  day.append(dailywide.with_columns(pl.lit(r).alias('summary')))
  for k,f in fs.items():
   st=f.group_by('ts_code').agg(pl.col(metrics+['ru_percent']).mean()).sort('ts_code')
   sw=f.group_by('window','ts_code').agg(pl.col(metrics).mean()).group_by('window').agg(pl.col(metrics).mean()).sort('window')
   by[r,k]=st,sw
   row=dict(summary=r,arm=k,slot=slots[k])
   for m in metrics+['ru_percent']:
    loss=st[m].mean();base=by[r,'full'][0][m].mean()
    row[m]=loss; row['delta_'+m]=loss-base
    if m in metrics:row['pct_'+m]=100*(loss/base-1)
   tab.append(row)
   if r=='42' and k in origin:
    ref=next(z for z in csv.DictReader((frozen/'summary.csv').open()) if z['variant']==origin[k])
    for m in metrics+['ru_percent']:same(row[m],float(ref['stock_equal_'+m]))
  for m in metrics:
   group_tests=[]
   for x,y in pairs:
    sd=by[r,x][0][m].to_numpy()-by[r,y][0][m].to_numpy()
    wd=by[r,x][1][m].to_numpy()-by[r,y][1][m].to_numpy()
    diff=(daily[m][x+'__'+m]-daily[m][y+'__'+m]).to_numpy()
    ident=dict(summary=r,metric=m,left=x,right=y)
    for code,d in zip(by[r,x][0]['ts_code'],sd):stocks.append(dict(**ident,stock=code,diff=d))
    for wi,d in enumerate(wd):win.append(dict(**ident,window=wi,diff=d))
    test=dm_test(diff,bandwidth=5)
    ci=block_bootstrap_ci(diff,block_length=5,reps=5000,seed=42)
    assert test['days']==1080 and test['status']=='ok'
    row=dict(**ident,stock_equal=sd.mean(),positive_stocks=int((sd>0).sum()),positive_windows=int((wd>0).sum()),day_equal=test['mean_difference'],dm=test['dm_stat'],days=test['days'],p=test['pvalue'],lo=ci[0],hi=ci[1])
    if r in ['mean','ensemble']:
     for l in (1,10):
      row[f'p_bw{l}']=dm_test(diff,bandwidth=l)['pvalue']
      row[f'lo_{l}'],row[f'hi_{l}']=block_bootstrap_ci(diff,block_length=l,reps=5000,seed=42)
    if r=='42' and x in origin and y in origin:
     old=[z for z in read(frozen/'paired_tests.json') if z['left']==origin[x] and z['right']==origin[y] and z['metric']==m]
     if old:
      same([test['mean_difference'],test['dm_stat'],*ci],[old[0]['mean_difference'],old[0]['dm_stat'],*old[0]['block_bootstrap_95pct']])
    group_tests.append(row)
   for p in ['p','p_bw1','p_bw10']:
    if p not in row:continue
    for t,a in zip(group_tests,multipletests([z[p]for z in group_tests],method='holm')[1]):t[p+'_holm10']=a
   tests+=group_tests
 if len(seeds)>1:
  for m in metrics:
   tt=[z for z in tests if z['summary'] in list(map(str,seeds)) and z['metric']==m]
   assert len(tt)==30
   for z,p in zip(tt,multipletests([e['p']for e in tt],method='holm')[1]):z['p_holm30']=p
 for z in tests:
  for f in ['p_bw1','lo_1','hi_1','p_bw10','lo_10','hi_10','p_holm10','p_bw1_holm10','p_bw10_holm10','p_holm30']:z.setdefault(f,None)
 tests=[{k:r.get(k) for k in tests[0]}for r in tests]
 for n,v in [('scores',tab),('paired',tests),('windows',win),('stocks',stocks)]:writecsv(out/(n+'.csv'),v)
 pl.concat(day).write_parquet(out/'daily.parquet')
 print('Stock-equal levels and increases')
 for z in tab:print(z['summary'],z['arm'],round(z['qlike'],7),round(z['delta_qlike'],7),round(z['pct_qlike'],4))
 for z in tests:
  if z['metric']=='qlike' and z['summary'] in ['mean','ensemble','42']:print(z['summary'],z['left'],z['right'],round(z['day_equal'],6),round(z['lo'],6),round(z['hi'],6),format(z['p_holm10'],'.3g'),z['positive_stocks'],z['positive_windows'])
if __name__=='__main__':
 seeds=[42] if '--p0' in sys.argv else [42,43,44]
 score(seeds,here/('p0' if len(seeds)==1 else 'results'))
