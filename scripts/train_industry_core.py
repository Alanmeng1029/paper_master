"""Frozen pooled-69 OLS/LSTM runner, with explicit channels and verified resume."""
import argparse
import json
import resource
import time
from pathlib import Path
import tempfile
import numpy as np
import polars as pl
import torch
import yaml
from intraday_volatility.industry_core import CHANNELS, VERSION, digest, assert_predictions
from intraday_volatility.fixed81_contract import fitting_windows
from intraday_volatility.fixed81_nextday import nextday_fitting_windows
from intraday_volatility.fixed81_neural_data import split_for_neural,pack_training_slices
from intraday_volatility.fixed81_estimators import fit_paper_lstm, require_mps, PaperLSTM
from intraday_volatility.io import atomic_json,atomic_parquet


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task',choices=['30m','60m','daily2daily','intraday60m2daily'],default='30m')
    p.add_argument('--model',choices=['ols','lstm'],required=True)
    p.add_argument('--scheme',choices=list(CHANNELS),required=True)
    p.add_argument('--seed',type=int,choices=[42,43,44],default=42)
    p.add_argument('--window',type=int,choices=range(5))
    p.add_argument('--resume',action='store_true')
    p.add_argument('--version',default=VERSION)
    a=p.parse_args()
    if a.model=='ols' and (a.task not in ['30m','60m'] or a.scheme=='E' or a.seed!=42):raise ValueError('OLS only formal A-D intraday seed42')
    project=Path(__file__).resolve().parent.parent; root=project/'artifacts/research_v3_author'; dest=root/a.version
    cfg=yaml.safe_load((project/'configs/author_v3_mlp_mps.yaml').read_text())
    freeze=json.loads((dest/'freeze.json').read_text())
    if freeze['version']!=a.version:raise ValueError('freeze version differs')
    if a.task=='60m' and a.version!='industry_core_60m_frozen_v1':raise ValueError('60m requires independent frozen version')
    codes=freeze['training_members'];assert len(codes)==69
    calendar=pl.read_parquet(root/'reference/trading_calendar.parquet').filter('is_observed_market_day')['trade_date'].to_list()
    features=[dest/f'features/task={a.task}/scheme={a.scheme}/stock={c}/rows.parquet' for c in codes]
    for path in features:
        if digest(path)!=freeze['output_hashes'][str(path)]:raise ValueError(f'changed feature cache {path}')
    width=(160 if a.task=='30m' else 80 if a.task=='60m' else 20 if a.task=='daily2daily' else 23)*len(CHANNELS[a.scheme])
    columns=[f'f_{i:04}' for i in range(width)]
    seq=80 if a.task=='60m' else 20 if a.task in ['30m','daily2daily'] else 23
    channels=width//seq
    windows=list(fitting_windows(len(calendar))) if a.task in ['30m','60m'] else list(nextday_fitting_windows(len(calendar),validation_days=250))
    assert len(windows)==5
    hashes={str(path):digest(path) for path in [Path(__file__).resolve(),project/'src/intraday_volatility/industry_core.py',project/'src/intraday_volatility/fixed81_estimators.py',project/'src/intraday_volatility/fixed81_neural_data.py',project/'src/intraday_volatility/fixed81_contract.py',project/'src/intraday_volatility/fixed81_nextday.py',project/'configs/author_v3_mlp_mps.yaml',dest/'freeze.json']}
    identity={'version':a.version,'task':a.task,'model':a.model,'scheme':a.scheme,'seed':a.seed,'training_members':codes,'pooling_scope':'pooled','input_channels':CHANNELS[a.scheme],'sequence_length':seq,'channels':channels,'hashes':hashes,'torch':str(torch.__version__),'numpy':np.__version__,'windows':windows}
    identity=json.loads(json.dumps(identity))
    job=dest/f'runs/task={a.task}/model={a.model}/scheme={a.scheme}/seed={a.seed}'
    if job.exists():
        if not a.resume:raise ValueError('existing run requires --resume')
        if json.loads((job/'run.json').read_text())['identity']!=identity:raise ValueError('changed resume identity')
    job.mkdir(parents=True,exist_ok=True)
    atomic_json({'status':'running','identity':identity},job/'run.json')
    torch.set_num_threads(4)
    device=require_mps() if a.model=='lstm' else None
    for wi in ([a.window] if a.window is not None else range(5)):
        wr=job/f'window={wi}'; marker=wr/'complete.json'
        if marker.exists():
            prior=json.loads(marker.read_text())
            for name,value in prior['output_hashes'].items():
                if digest(wr/name)!=value:raise ValueError('corrupt resumed output')
            print({'window':wi,'status':'reused_verified'},flush=True);continue
        started=time.perf_counter();wr.mkdir(exist_ok=True);audits=[]
        with tempfile.TemporaryDirectory(prefix='industry-core-') as temp:
            temp=Path(temp)
            for c,path in zip(codes,features,strict=True):
                frame=pl.read_parquet(path)
                if a.task in ['30m','60m']:
                    start,end,finish=windows[wi]
                    parts,rows=split_for_neural(frame,calendar,start,end,finish,8 if a.task=='30m' else 4,250)
                    if a.model=='ols':parts['train']=pl.concat([parts['train'],parts['validation']])
                    audits.extend(rows)
                else:
                    w=windows[wi];parts={}
                    for name,left,right in [('train',w['train_start'],w['train_end']),('validation',w['validation_start'],w['validation_end']),('test',w['test_start'],w['test_end'])]:
                        grid=frame.filter((pl.col('trade_date')>=calendar[left])&(pl.col('trade_date')<calendar[right]))
                        if grid.height!=right-left:raise ValueError('incomplete next-day split')
                        parts[name]=grid.filter('sample_eligible')
                        if parts[name].is_empty():raise ValueError('empty eligible split')
                        audits.append({'ts_code':c,'split':name,'grid_rows':grid.height,'retained':parts[name].height,'excluded':grid.height-parts[name].height})
                    if max(parts['train']['target_trade_date'])>calendar[w['validation_start']] or max(parts['validation']['target_trade_date'])>=calendar[w['test_start']]:raise ValueError('nextday embargo failure')
                for name,f in parts.items():f.write_parquet(temp/f'{c}-{name}.parquet')
            checkpoint=wr/'checkpoints/pooled';checkpoint.mkdir(parents=True,exist_ok=True)
            if a.model=='ols':
                # Original author OLS includes an intercept and fits all 1000+ days.
                design_width=width+1
                xx=np.zeros((design_width,design_width));xy=np.zeros(design_width);count=0
                for c in codes:
                    f=pl.read_parquet(temp/f'{c}-train.parquet');x=np.column_stack((np.ones(f.height),f.select(columns).to_numpy()));y=f['target_log_rv'].to_numpy();xx+=x.T@x;xy+=x.T@y;count+=len(y)
                condition=float(np.linalg.cond(xx));rank=int(np.linalg.matrix_rank(xx))
                atomic_json({'condition_number':condition,'rank':rank,'width':design_width},wr/'design_audit.json')
                if rank<design_width:raise ValueError('singular OLS design; inspect design_audit.json; no Ridge fallback')
                beta=np.linalg.solve(xx,xy);np.save(checkpoint/'coefficients.npy',beta)
                restored=np.load(checkpoint/'coefficients.npy')
                training={'training_rows':count,'condition_number':condition,'rank':rank,'intercept':True}
            else:
                x,y=pack_training_slices([temp/f'{c}-train.parquet' for c in codes],columns,temp/'train.bin')
                vx,vy=pack_training_slices([temp/f'{c}-validation.parquet' for c in codes],columns,temp/'valid.bin')
                model,xstats,ystats,training=fit_paper_lstm(x,y,vx,vy,sequence_length=seq,channels=channels,seed=a.seed,epochs=100,batch_size=1024,patience=10,learning_rate=.001,normalization_block_rows=8192,progress=lambda row:print({'task':a.task,'scheme':a.scheme,'seed':a.seed,'window':wi,**row},flush=True))
                torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},checkpoint/'weights.pt')
                np.savez(checkpoint/'normalization.npz',x_mean=xstats.mean,x_variance=xstats.variance,y_mean=ystats.mean,y_variance=ystats.variance)
                restored=PaperLSTM(seq,channels).to(device);restored.load_state_dict(torch.load(checkpoint/'weights.pt',map_location=device,weights_only=True));restored.eval()
                stats=np.load(checkpoint/'normalization.npz')
                del x,y,vx,vy
            predictions=[];maximum_reload_error=0.
            for c in codes:
                f=pl.read_parquet(temp/f'{c}-test.parquet');x=f.select(columns).to_numpy()
                if a.model=='ols':
                    design=np.column_stack((np.ones(f.height),x));pred=design@beta;again=design@restored
                else:
                    pred_parts=[];reload_parts=[]
                    with torch.no_grad():
                        for offset in range(0,len(x),1024):
                            raw=x[offset:offset+1024]
                            batch=torch.from_numpy(np.asarray(xstats.transform(raw),dtype=np.float32)).to(device)
                            pred_parts.append(ystats.inverse(model(batch).view(-1).cpu().numpy().astype(np.float64)))
                            loaded=np.asarray((raw-stats['x_mean'])/np.sqrt(stats['x_variance']),dtype=np.float32)
                            reload_parts.append(restored(torch.from_numpy(loaded).to(device)).view(-1).cpu().numpy().astype(np.float64)*np.sqrt(stats['y_variance'])+stats['y_mean'])
                    pred=np.concatenate(pred_parts);again=np.concatenate(reload_parts)
                np.testing.assert_allclose(pred,again,rtol=1e-6,atol=1e-6)
                maximum_reload_error=max(maximum_reload_error,float(np.max(np.abs(pred-again))))
                keys=[col for col in ['ts_code','trade_date','target_trade_date','session','time_block','target_log_rv'] if col in f.columns]
                predictions.append(f.select(keys).with_columns(pl.Series('prediction_log_rv',pred),pl.lit(wi).alias('window')))
            result=pl.concat(predictions);assert_predictions([result]);atomic_parquet(result,wr/'predictions.parquet')
            atomic_json(audits,wr/'sample_audit.json');atomic_json({'stocks':codes,'feature_columns':columns,'training':training,'reload_max_abs_error':maximum_reload_error},wr/'models.json')
        outputs=[p for p in wr.rglob('*') if p.is_file() and p!=marker]
        complete={'window':wi,'seconds':time.perf_counter()-started,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'rows':result.height,'checkpoint_reload_passed':True,'output_hashes':{str(p.relative_to(wr)):digest(p) for p in outputs}}
        atomic_json(complete,marker);print(complete,flush=True)
        if a.model=='lstm':del model,restored;torch.mps.empty_cache()
    for path,value in hashes.items():
        if digest(path)!=value:raise ValueError('source changed during run')
    completed=sorted(job.glob('window=*/complete.json'))
    result=pl.concat([pl.read_parquet(p.parent/'predictions.parquet') for p in completed]);assert_predictions([result]);atomic_parquet(result,job/'predictions.parquet')
    atomic_json({'status':'complete' if len(completed)==5 else 'pilot_complete','identity':identity,'completed_windows':[json.loads(p.read_text())['window'] for p in completed]},job/'run.json')
if __name__=='__main__':main()
