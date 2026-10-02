"""Paper-supplement fixed81 LSTM with MPS-only fitting and best weights."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np
import polars as pl
import torch
import yaml

from intraday_volatility.fixed81_checkpoint import verify_identity, verify_window
from intraday_volatility.fixed81_contract import fitting_windows, validate_features
from intraday_volatility.fixed81_estimators import fit_paper_lstm, require_mps
from intraday_volatility.fixed81_neural_data import split_for_neural, pack_training_slices
from intraday_volatility.io import atomic_json, atomic_parquet


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=Path('configs/author_v3_mlp_mps.yaml'))
    p.add_argument('--scheme',choices=['universal','augmented','industry-universal','industry-augmented'],required=True)
    p.add_argument('--horizon',type=int,choices=[10,30,60],default=30)
    p.add_argument('--max-stocks',type=int)
    p.add_argument('--max-windows',type=int)
    p.add_argument('--max-epochs',type=int)
    p.add_argument('--window-index',type=int)
    p.add_argument('--execution-batch-size',type=int)
    p.add_argument('--sequence-layout',choices=['block','day'],default='block')
    p.add_argument('--output-root',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    limits=[args.max_stocks,args.max_windows,args.max_epochs,args.execution_batch_size]
    if any(v is not None and v<1 for v in limits): raise ValueError('positive bounds required')
    if args.window_index is not None and args.window_index<0: raise ValueError('nonnegative window index required')
    if args.window_index is not None and args.max_windows is not None: raise ValueError('choose window-index or max-windows')
    adapted=any(v is not None for v in limits) or args.window_index is not None
    if adapted and args.output_root is None: raise ValueError('bounded validation or execution adaptation needs explicit output root')
    project=args.config.resolve().parent.parent
    cfg=yaml.safe_load(args.config.read_text()); root=project/cfg['artifact_root']
    locked={'lstm_hidden':[128,64],'neural_refit':False,'batch_size':1024,
            'neural_learning_rate':0.001,'patience':10,'lstm_epochs':100,'validation_days':250}
    for key,value in locked.items():
        if cfg.get(key)!=value: raise ValueError(f'configuration differs from locked paper LSTM: {key}')
    bounded=(args.max_stocks is not None or args.max_windows is not None
             or args.window_index is not None
             or (args.max_epochs is not None and args.max_epochs<int(cfg['lstm_epochs'])))
    batch_size=args.execution_batch_size or int(cfg['batch_size'])
    if cfg['runtime']['device']!='mps': raise ValueError('LSTM must use the Mac GPU configuration (device: mps)')
    # A dry run is a read-only resource estimate and remains useful from a
    # shell where MPS is hidden. Actual fitting still refuses every CPU path.
    device=None if args.dry_run else require_mps()
    device_name='mps' if torch.backends.mps.is_available() else 'unavailable'
    torch.set_num_threads(int(cfg['runtime']['threads']))
    horizon=args.horizon
    bins=240//horizon
    obs=root/cfg['fixed_observation_directory']/f'horizon={horizon}'
    members_file=root/'reference/fixed_universe/members.parquet'
    members=pl.read_parquet(members_file)['ts_code'].sort().to_list()
    if len(members)!=81 or len(set(members))!=81: raise ValueError('wrong fixed81 inventory')
    if sorted(p.parent.name[6:] for p in obs.glob('stock=*/observations.parquet'))!=members: raise ValueError('observation inventory mismatch')
    manifest=json.loads((obs/'manifest.json').read_text())
    if manifest['asset']!='author_v3_fixed81_observations' or manifest['config']['fixed_universe_id']!=cfg['fixed_universe']['id'] or manifest['config']['horizon_minutes']!=horizon:
        raise ValueError('wrong observation identity')
    policy=cfg['zero_rv_policy']
    if policy not in ('origin-only','origin-and-target') or manifest['config'].get('zero_flag')!='author_ffill_rv_equals_zero_before_clip_v1':
        raise ValueError('this baseline requires the confirmed zero flag contract')
    industry_mode=args.scheme.startswith('industry-')
    augmented_mode=args.scheme.endswith('augmented')
    if industry_mode and args.max_stocks is not None:
        raise ValueError('industry schemes use the frozen 69-stock universe; max-stocks is not allowed')
    if industry_mode:
        industry_root=root/'industry_inputs'/f'horizon={horizon}'
        industry_manifest=json.loads((industry_root/'manifest.json').read_text())
        mapping=pl.read_parquet(industry_root/'members.parquet').sort('ts_code')
        if industry_manifest.get('asset')!='fixed81_static_industry_loo_inputs_v1' or mapping.height!=69 or mapping['industry'].n_unique()!=15:
            raise ValueError('wrong industry input identity')
        codes=mapping['ts_code'].to_list()
        group_pairs=[(row['industry'],row['ts_code']) for row in mapping.group_by('industry').agg(pl.col('ts_code').sort()).sort('industry').iter_rows(named=True)]
        if min(len(group) for _,group in group_pairs)<2: raise ValueError('industry LSTM cannot include singleton groups')
    else:
        industry_root=None
        codes=members[:args.max_stocks] if args.max_stocks else members
        group_pairs=[('pooled',codes)]
    calendar_file=root/'reference/trading_calendar.parquet'
    calendar=pl.read_parquet(calendar_file).filter(pl.col('is_observed_market_day')).sort('trade_date')['trade_date'].to_list()
    all_windows=list(fitting_windows(len(calendar),int(cfg['initial_train_days']),int(cfg['update_days'])))
    window_specs=list(enumerate(all_windows))
    if args.window_index is not None:
        if args.window_index>=len(window_specs): raise ValueError('window index out of range')
        window_specs=[window_specs[args.window_index]]
    elif args.max_windows:
        window_specs=window_specs[:args.max_windows]
    epochs=args.max_epochs or int(cfg['lstm_epochs'])
    if epochs>int(cfg['lstm_epochs']): raise ValueError('pilot epoch cap cannot exceed formal specification')
    width=20*bins*(2 if augmented_mode else 1)
    columns=[f'f_{i:04}' for i in range(width)]
    base_channels=2 if augmented_mode else 1
    sequence_length=20*bins if args.sequence_layout=='block' else 20
    channels=base_channels if args.sequence_layout=='block' else bins*base_channels
    if sequence_length*channels != width: raise ValueError('LSTM layout does not preserve every feature')
    if args.dry_run:
        # Diagnostic only: independently count eligible rows before fitting.
        zero={c:pl.read_parquet(obs/f'stock={c}/observations.parquet',columns=['rv_zero_before_clip'])['rv_zero_before_clip'].to_numpy() for c in codes}
        row_counts=[]
        for wi,(start,end,_) in window_specs:
            for _,group in group_pairs:
                n=sum(int(((~zero[c][:-1]) if policy=='origin-only' else
                           (~zero[c][:-1] & ~zero[c][1:]))
                          [start*bins:(end-int(cfg['validation_days']))*bins].sum()) for c in group)
                row_counts.append({'window':wi,'stocks':len(group),'training_rows':n})
        print({'model':'lstm','scheme':args.scheme,'horizon':horizon,'stocks':len(codes),'windows':len(window_specs),'width':width,
               'bounded':bounded,
               'max_epochs':epochs,'first_test_origin':str(calendar[window_specs[0][1][1]]),
               'window_indices':[wi for wi,_ in window_specs],'execution_batch_size':batch_size,
               'validation_days':cfg['validation_days'],'seed':cfg['seed'],'refit':False,'device':device_name,'cpu_fallback':False,
               'sequence_layout':args.sequence_layout,'sequence_length':sequence_length,'channels':channels,'row_counts':row_counts})
        return
    binary=project/'rust/target/release/intraday-vol-features-v3-rust'
    market=obs/'market_observations.parquet'
    sources=['fixed81_contract.py','fixed81_checkpoint.py','fixed81_estimators.py','fixed81_neural_data.py']
    inputs=[args.config.resolve(),Path(__file__).resolve(),binary,market,members_file,calendar_file,obs/'manifest.json',
            project.parent/'备选论文/Volatility Forecasting Markdown.md',*[project/'src/intraday_volatility'/s for s in sources],
            *[obs/f'stock={code}/observations.parquet' for code in members]]
    if industry_mode:
        inputs.extend([industry_root/'manifest.json',industry_root/'members.parquet',project/'src/intraday_volatility/fixed81_industry.py'])
        if augmented_mode:
            inputs.extend(industry_root/f'stock={code}/industry_loo_observations.parquet' for code in codes)
    hashes={str(p):digest(p) for p in inputs}
    identity={'hashes':hashes,'codes':codes,'scheme':args.scheme,'horizon':horizon,
              'windows':[window for _,window in window_specs],'window_indices':[wi for wi,_ in window_specs],
              'epochs':epochs,'execution_batch_size':batch_size,
              'sequence_layout':args.sequence_layout,'sequence_length':sequence_length,'channels':channels,
              'python':sys.version,'torch':str(torch.__version__),'numpy':np.__version__,'device':str(device),'cpu_fallback':False}
    # JSON round trip normalizes window tuples for strict resumed comparison.
    identity=json.loads(json.dumps(identity))
    default_family='experiments_fixed81_industry_lstm' if industry_mode else 'experiments_fixed81_lstm_mps'
    dest=args.output_root or root/default_family/f'horizon={horizon}/model=lstm/scheme={args.scheme}'
    if dest.exists():
        if not args.resume: raise ValueError('existing run requires explicit verified resume')
        verify_identity(json.loads((dest/'run.json').read_text()).get('identity'),identity)
    else: dest.mkdir(parents=True)
    atomic_json({'status':'running','identity':identity},dest/'run.json')
    started=time.perf_counter(); all_predictions=[]; window_audits=[]; sample_audits=[]
    for window,(start,end,finish) in window_specs:
        window_root=dest/f'window={window}'
        marker=window_root/'complete.json'
        if marker.exists():
            complete=json.loads(marker.read_text()); verify_window(window_root,complete['output_hashes'])
            models=json.loads((window_root/'models.json').read_text())['models']
            for model in models:
                for name,value in model['checkpoint_hashes'].items():
                    if digest(window_root/name)!=value: raise ValueError('corrupt neural weights or normalization')
            all_predictions.append(pl.read_parquet(window_root/'predictions.parquet'))
            sample_audits.extend(json.loads((window_root/'sample_audit.json').read_text()))
            window_audits.append(complete); print({'window':window,'status':'reused_verified'},flush=True)
            continue
        before=time.perf_counter(); local_audits=[]; predictions=[]; models=[]
        with tempfile.TemporaryDirectory(prefix='fixed81-lstm-') as name:
            tmp=Path(name)
            def feature(code):
                output=tmp/'feature.parquet'
                market_input=(industry_root/f'stock={code}/industry_loo_observations.parquet') if industry_mode and augmented_mode else market
                subprocess.run([str(binary),'--input',str(obs/f'stock={code}/observations.parquet'),
                    '--market-input',str(market_input),'--output',str(output),'--horizon',str(horizon),'--model','mlp',
                    '--scheme','augmented' if augmented_mode else 'universal','--zero-policy',policy],check=True,capture_output=True)
                frame=pl.read_parquet(output); output.unlink()
                if sorted(c for c in frame.columns if c.startswith('f_'))!=columns: raise ValueError('wrong LSTM source feature order/width')
                validate_features(frame,code,calendar,bins,columns)
                return frame
            for group_id,group in group_pairs:
                for code in group:
                    parts,audits=split_for_neural(feature(code),calendar,start,end,finish,bins,int(cfg['validation_days']))
                    local_audits.extend(dict(row,window=window) for row in audits)
                    for split in ['train','validation']:
                        parts[split].select(columns+['target_log_rv']).write_parquet(tmp/f'{code}-{split}.parquet')
                    parts['test'].select(['ts_code','trade_date','target_trade_date','session','time_block','target_log_rv',*columns]).write_parquet(tmp/f'{code}-test.parquet')
                x,y=pack_training_slices([tmp/f'{c}-train.parquet' for c in group],columns,tmp/'train.bin')
                vx,vy=pack_training_slices([tmp/f'{c}-validation.parquet' for c in group],columns,tmp/'valid.bin')
                for code in group:
                    for split in ['train','validation']: (tmp/f'{code}-{split}.parquet').unlink()
                def progress(row): print({'window':window,'model':group_id,**row},flush=True)
                model,xstats,ystats,audit=fit_paper_lstm(x,y,vx,vy,
                    sequence_length=sequence_length,channels=channels,
                    seed=int(cfg['seed']),epochs=epochs,batch_size=batch_size,
                    patience=int(cfg['patience']),learning_rate=float(cfg['neural_learning_rate']),progress=progress)
                model_root=window_root/'checkpoints'/group_id; model_root.mkdir(parents=True,exist_ok=True)
                weights=model_root/'weights.pt'; stats=model_root/'normalization.npz'
                # Portable checkpoint storage; all model computation remains MPS.
                torch.save({name:value.detach().cpu() for name,value in model.state_dict().items()},weights)
                np.savez(stats,x_mean=xstats.mean,x_variance=xstats.variance,y_mean=ystats.mean,y_variance=ystats.variance)
                models.append({'stocks':group,'training_rows':len(y),'validation_rows':len(vy),'seed':cfg['seed'],
                    'feature_columns':columns,'execution_batch_size':batch_size,
                    'sequence_layout':args.sequence_layout,'sequence_length':sequence_length,'channels':channels,
                    'training_audit':audit,
                    'checkpoint_hashes':{str(p.relative_to(window_root)):digest(p) for p in [weights,stats]}})
                del x,y,vx,vy
                (tmp/'train.bin').unlink(); (tmp/'valid.bin').unlink()
                for code in group:
                    test_path=tmp/f'{code}-test.parquet'; test=pl.read_parquet(test_path); test_path.unlink()
                    values=test.select(columns).to_numpy(); predicted=[]
                    with torch.no_grad():
                        for offset in range(0,len(values),batch_size):
                            batch=np.asarray(xstats.transform(values[offset:offset+batch_size]),dtype=np.float32)
                            predicted.append(ystats.inverse(model(torch.from_numpy(batch).to(device)).view(-1).cpu().numpy().astype(np.float64)))
                    pred=np.concatenate(predicted)
                    if not np.isfinite(pred).all(): raise ValueError('nonfinite neural prediction')
                    predictions.append(test.select('ts_code','trade_date','target_trade_date','session','time_block','target_log_rv')
                        .with_columns(pl.Series('prediction_log_rv',pred),pl.lit(window).alias('window')))
        frame=pl.concat(predictions); atomic_parquet(frame,window_root/'predictions.parquet')
        atomic_json({'models':models},window_root/'models.json'); atomic_json(local_audits,window_root/'sample_audit.json')
        complete={'window':window,'train_start':str(calendar[start]),'validation_start':str(calendar[end-int(cfg['validation_days'])]),
            'first_test_origin':str(calendar[end]),'train_rows_per_stock':(end-start-int(cfg['validation_days']))*bins,
            'validation_rows_per_stock':int(cfg['validation_days'])*bins,'test_rows_per_stock':(finish-end)*bins-int(finish==len(calendar)),
            'rows':frame.height,'seconds':time.perf_counter()-before,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'output_hashes':{name:digest(window_root/name) for name in ['predictions.parquet','models.json','sample_audit.json']}}
        atomic_json(complete,marker); all_predictions.append(frame); window_audits.append(complete); sample_audits.extend(local_audits)
        print(complete,flush=True)
    for name,value in hashes.items():
        if digest(Path(name))!=value: raise ValueError('input changed during training')
    result=pl.concat(all_predictions).sort(['trade_date','ts_code','session','time_block'])
    if result.unique(['ts_code','trade_date','session','time_block']).height!=result.height: raise ValueError('duplicate predictions')
    atomic_parquet(result,dest/'predictions.parquet'); atomic_json(window_audits,dest/'window_audit.json')
    atomic_json({'zero_rv_policy':policy,'splits':sample_audits},dest/'sample_audit.json')
    atomic_json({'model':'lstm','scheme':args.scheme,'horizon':horizon,'bounded':bounded,'fixed_members':len(codes),
        'industries':len(group_pairs) if industry_mode else None,'excluded_singleton_stocks':12 if industry_mode else 0,
        'industry_feature':'leave-one-out peer mean log_rv' if industry_mode and augmented_mode else None,
        'windows':len(window_specs),'window_indices':[wi for wi,_ in window_specs],
        'execution_batch_size':batch_size,'author_batch_size':int(cfg['batch_size']),
        'sequence_layout':args.sequence_layout,'sequence_length':sequence_length,'channels':channels,
        'rows':result.height,'refit':False,'zero_rv_policy':policy,'author_deviation':True,'device':str(device),'cpu_fallback':False,
        'model_provenance':'paper_appendix_B_supplement_no_author_script',
        'sequence_layout_provenance':'paper_prescribes_lag_window_but_not_tensor_layout',
        'ensemble_deviation':'single seed42 instead of paper ten-model ensemble',
        'attempt_seconds':time.perf_counter()-started,'total_window_seconds':sum(w['seconds'] for w in window_audits),
        'peak_rss_bytes':max(w['peak_rss_bytes'] for w in window_audits),'identity':identity},dest/'manifest.json')
    atomic_json({'status':'complete','identity':identity},dest/'run.json')


if __name__=='__main__': main()
