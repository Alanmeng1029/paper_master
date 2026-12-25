"""Same stocks and dates, controlled increments and direct difference of increments."""
import numpy as np
import polars as pl
from prepare import pd,OUT,WORK,OLD,V2,atomic_json,read
from slot_ols import setup,ld,MODELS,SCHEMES
from intraday_volatility.linkage_report import load_v2,weights
from report_industry_existing_robustness import loss_matrices,bootstrap_statistics,inference,holm_adjust

PAIRS=[('A','B'),('B','I'),('I','IK'),('K','IK'),('B','IK'),('I','K')]
def execute():
    setup()
    alltests=[];scores=[];bystock=[];checks=[];effects=[]
    for h in (30,60):
        frames=[]
        for w in range(5):
            p=ld.get_panel(h,w,69)
            path=WORK/'ols'/str(h)
            info=read(path/f'{w}.json')
            assert info['sha']==pd.digest(path/f'{w}.parquet') and info['full_rank']
            f=pl.read_parquet(path/f'{w}.parquet').sort(pd.KEYS)
            ref=p.reference().sort(pd.KEYS)
            assert f.select(ref.columns).equals(ref)
            for s in ['B','I','K','IK']:
                orig=load_v2(V2,h,w,'ols_'+s,ref)
                error=abs(f[s]-orig['prediction_log_rv']).max()
                checks.append(dict(h=h,w=w,scheme=s,max_log_diff=error,rows=f.height))
                assert error<1e-6,(h,w,s,error)
            frames.append(f)
        f=pl.concat(frames)
        assert f.height==ld.CFG['expected_rows'][str(h)]['69'] and f.select([k for k in pd.KEYS if k!='window']).n_unique()==f.height
        for metric in ['qlike','log_mse']:
            losses=f.select("trade_date","ts_code","window")
            for key in MODELS:
                d=(f["target_log_rv"]-f[key]).to_numpy()
                loss=np.expm1(d)-d if metric=="qlike" else d**2
                assert np.isfinite(loss).all()
                losses=losses.with_columns(pl.Series(key,loss))
            dates,codes,n,V=loss_matrices(losses,MODELS)
            assert len(dates)==1081 and len(codes)==69
            means={s:v.sum(0)/n.sum(0) for s,v in V.items()}
            wins=losses.group_by("window","ts_code").agg(pl.col(MODELS).mean()).group_by('window').agg(pl.col(MODELS).mean()).sort('window')
            for k,values in means.items():
                scores.append(dict(horizon=h,metric=metric,model=k,rows=f.height,loss=values.mean(),**{f'w{i}':float(v) for i,v in enumerate(wins[k])}))
                bystock.extend(dict(horizon=h,metric=metric,model=k,ts_code=c,loss=z) for c,z in zip(codes,values))
            industry='行业核心实验/现有预测稳健性复核' if h==30 else '60分钟行业扩展/全量结果'
            old=pl.read_csv(OUT.parent/industry/'model_summary.csv').filter((pl.col("model")=='ols')&(pl.col('task')==f'{h}m')&(pl.col("scheme")=='A'))[metric].item()
            assert abs(means['A'].mean()-old)<1e-8,(metric,h,means['A'].mean(),old)
            for block in [5,1,10]:
                W=weights(tuple(dates),block)
                denom=W@n
                assert (denom>0).all()
                samples={s:((W@v)/denom).mean(1) for s,v in V.items()}
                for a,b in PAIRS:
                    d0=means[a]-means[b]
                    d1=means[a+'_slot']-means[b+'_slot']
                    w0=wins[a].to_numpy()-wins[b].to_numpy()
                    w1=wins[a+'_slot'].to_numpy()-wins[b+'_slot'].to_numpy()
                    s0=samples[a]-samples[b];s1=samples[a+'_slot']-samples[b+'_slot']
                    for kind,d,wins_d,bootstrap in [('base',d0,w0,s0),('controlled',d1,w1,s1),('change',d1-d0,w1-w0,s1-s0)]:
                        alltests.append(dict(horizon=h,metric=metric,block=block,kind=kind,comparison=f'{a}->{b}',family='main' if (a,b) in PAIRS[:4] else 'secondary',
                            **inference(d.mean(),bootstrap),p_holm=None,wins=int((d>0).sum()),windows=int((wins_d>0).sum()),median=float(np.median(d)),
                            relative_pct=float(100*d.mean()/means[a+('_slot' if kind=='controlled' else '')].mean()) if kind!='change' else None))
                if block==5:
                    for key in SCHEMES:
                        base=means[key];new=means[key+'_slot']
                        effects.append(dict(horizon=h,metric=metric,scheme=key,**inference((base-new).mean(),samples[key]-samples[key+'_slot']),p_holm=None))
        weights.cache_clear()
    for family in ('main','secondary'):
        for kind in ('base','controlled','change'):
            holm_adjust([r for r in alltests if r['metric']=='qlike' and r['block']==5 and r['kind']==kind and r['family']==family])
    holm_adjust([r for r in effects if r['metric']=='qlike'])
    for key,rows in [('slot_tests',alltests),('slot_scores',scores),('slot_by_stock',bystock),('slot_checks',checks),('slot_effects',effects)]:
        pl.DataFrame(rows,infer_schema_length=None).write_csv(OUT/f'{key}.csv')
    print('maximum error',max(r['max_log_diff'] for r in checks))
    for r in alltests:
        if r['metric']=='qlike' and r['block']==5:print(r['horizon'],r['comparison'],r['kind'],*[round(r[k],7) for k in ['improvement','ci_low','ci_high','p_holm','wins','windows']])
if __name__=="__main__":execute()
