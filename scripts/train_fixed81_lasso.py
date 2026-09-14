"""Author LASSO: Rust RV+return batches, native sklearn fit, fixed81 inventory.

Only the current fitting window is stored temporarily in a Fortran memmap.
The sklearn estimator keeps its native centering (not standardization), cyclic
coordinate descent, alpha/tolerance and stopping semantics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import tempfile
import time
import warnings
import sys
import sklearn

import numpy as np
import polars as pl
from sklearn.linear_model import Lasso
import yaml

from intraday_volatility.fixed81_contract import validate_features
from intraday_volatility.fixed81_checkpoint import verify_identity, verify_window
from intraday_volatility.io import atomic_json, atomic_parquet


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=Path('configs/author_v3.yaml'))
    p.add_argument('--scheme', choices=['single','universal'], required=True)
    p.add_argument('--horizon', type=int, choices=[10,30,60], default=30)
    p.add_argument('--max-windows', type=int)
    p.add_argument('--max-stocks', type=int)
    p.add_argument('--output-root', type=Path)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--resume', action='store_true', help='Reuse only content-verified complete windows from this exact run')
    args = p.parse_args()
    for limit in [args.max_windows,args.max_stocks]:
        if limit is not None and limit < 1: raise ValueError('positive validation limits required')
    bounded = args.max_windows is not None or args.max_stocks is not None
    if bounded and args.output_root is None: raise ValueError('bounded run requires --output-root')
    project = args.config.resolve().parent.parent
    cfg = yaml.safe_load(args.config.read_text())
    root = project / cfg['artifact_root']
    horizon = args.horizon
    bins = 240 // horizon
    obs = root / cfg.get('fixed_observation_directory', 'observations_fixed81') / f'horizon={horizon}'
    zero_policy = cfg.get('zero_rv_policy', 'retain')
    if zero_policy not in ('retain', 'origin-and-target'): raise ValueError('unsupported zero policy')
    members_file = root / 'reference/fixed_universe/members.parquet'
    members = pl.read_parquet(members_file)['ts_code'].sort().to_list()
    inventory = sorted(path.parent.name[6:] for path in obs.glob('stock=*/observations.parquet'))
    if len(members) != 81 or len(set(members)) != 81 or members != inventory:
        raise ValueError('fixed81 inventory mismatch')
    manifest = json.loads((obs/'manifest.json').read_text())
    if manifest.get('asset') != 'author_v3_fixed81_observations': raise ValueError('wrong observation asset')
    if manifest['config']['fixed_universe_id'] != cfg['fixed_universe']['id']: raise ValueError('wrong universe id')
    if manifest['config']['horizon_minutes'] != horizon: raise ValueError('wrong observation horizon')
    if zero_policy != 'retain' and manifest['config'].get('zero_flag') != 'author_ffill_rv_equals_zero_before_clip_v1':
        raise ValueError('zero flag contract missing from observations')
    codes = members[:args.max_stocks] if args.max_stocks else members
    calendar = pl.read_parquet(root/'reference/trading_calendar.parquet').filter(pl.col('is_observed_market_day')).sort('trade_date')['trade_date'].to_list()
    binary = project / 'rust/target/release/intraday-vol-features-v3-rust'
    market = obs / 'market_observations.parquet'
    if args.dry_run:
        first=20+int(cfg['initial_train_days'])
        starts=list(range(first,len(calendar),int(cfg['lasso_update_days'])))
        print({'model':'lasso','scheme':args.scheme,'stocks':len(codes),'windows':len(starts),
               'horizon':horizon,'first_origin':str(calendar[first]),'train_rows_per_stock':bins*int(cfg['lasso_train_days']),
               'temporary_X_bytes':8*(2*20*bins)*bins*int(cfg['lasso_train_days'])*(1 if args.scheme=='single' else len(codes)),
               'unfiltered_prediction_rows_upper_bound':((len(calendar)-first)*bins-1)*len(codes),
               'zero_rv_policy':zero_policy})
        return
    destination = args.output_root or root / cfg.get('fixed_experiment_directory', 'experiments_fixed81_reviewed') / f'horizon={horizon}/model=lasso/scheme={args.scheme}'
    if destination.exists() and not args.resume: raise ValueError(f'existing run cannot be overwritten: {destination}')
    inputs = [args.config.resolve(),Path(__file__).resolve(),project/'src/intraday_volatility/fixed81_contract.py',project/'src/intraday_volatility/fixed81_checkpoint.py',binary,market,members_file,obs/'manifest.json',project/'IntradayVoltility/hf_lasso.py',root/'reference/trading_calendar.parquet',*[obs/f'stock={code}/observations.parquet' for code in members]]
    hashes = {str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    identity={'content_hashes':hashes,'codes':codes,'max_windows':args.max_windows,'scheme':args.scheme,'horizon':horizon,
              'python':sys.version,'sklearn':sklearn.__version__,'numpy':np.__version__,'zero_rv_policy':zero_policy}
    if destination.exists():
        prior=json.loads((destination/'run.json').read_text())
        verify_identity(prior.get('identity'),identity)
    else: destination.mkdir(parents=True)
    atomic_json({'status':'running','bounded':bounded,'identity':identity},destination/'run.json')
    started = time.perf_counter()
    width = 2 * 20 * bins
    columns = [f'f_{i:04}' for i in range(width)]
    all_predictions, audits, sample_audit = [], [], []
    def eligible(frame, window, split):
        selected=frame.filter(pl.col('sample_eligible'))
        if not selected.height: raise ValueError(f'empty eligible {split}')
        sample_audit.append({'window':window,'split':split,'ts_code':frame['ts_code'][0],
                             'grid_rows':frame.height,'retained':selected.height,'excluded':frame.height-selected.height})
        return selected
    first = 20 + int(cfg['initial_train_days'])
    for window,end in enumerate(range(first,len(calendar),int(cfg['lasso_update_days']))):
        if args.max_windows is not None and window >= args.max_windows: break
        start = end-int(cfg['lasso_train_days'])
        finish = min(end+int(cfg['lasso_update_days']),len(calendar))
        ntrain = (end-start)*bins
        ntest = (finish-end)*bins-int(finish==len(calendar))
        window_root=destination/f'window={window}'
        complete=window_root/'complete.json'
        if complete.exists():
            saved=json.loads(complete.read_text())
            verify_window(window_root,saved['output_hashes'])
            if (saved['train_start'],saved['first_test_origin'],saved['train_rows_per_stock'],saved['test_rows_per_stock']) != (str(calendar[start]),str(calendar[end]),ntrain,ntest):
                raise ValueError('completed window disagrees with current time grid')
            audits.append(saved); all_predictions.append(pl.read_parquet(window_root/'predictions.parquet'))
            sample_audit.extend(json.loads((window_root/'sample_audit.json').read_text()))
            print({'window':window,'status':'reused_verified'},flush=True)
            continue
        window_started=time.perf_counter(); audit_start=len(sample_audit)
        groups = [[code] for code in codes] if args.scheme=='single' else [codes]
        window_predictions=[]; fitted=[]
        with tempfile.TemporaryDirectory(prefix='fixed81-lasso-') as tmp_name:
            tmp=Path(tmp_name)
            def feature(code):
                output=tmp/'features.parquet'
                subprocess.run([str(binary),'--input',str(obs/f'stock={code}/observations.parquet'),'--market-input',str(market),'--output',str(output),'--horizon',str(horizon),'--model','lasso','--scheme','universal','--zero-policy',zero_policy],check=True,capture_output=True)
                frame=pl.read_parquet(output)
                output.unlink()
                validate_features(frame,code,calendar,bins,columns)
                return frame
            for group in groups:
                # Cache only this fitting slice; variable eligible counts determine
                # allocation. No all-stock full-history feature table is retained.
                retained=0
                for code in group:
                    frame=feature(code)
                    train=frame.filter((pl.col('trade_date')>=calendar[start])&(pl.col('trade_date')<calendar[end]))
                    if train.height!=ntrain: raise ValueError('incomplete LASSO training window')
                    train=eligible(train,window,'train')
                    train.select(columns+['target_log_rv']).write_parquet(tmp/f'{code}.parquet')
                    retained+=train.height
                shape=(retained,width)
                x=np.memmap(tmp/'train.bin',dtype='float64',mode='w+',shape=shape,order='F')
                y=np.empty(shape[0],dtype='float64')
                offset=0
                for code in group:
                    train=pl.read_parquet(tmp/f'{code}.parquet')
                    (tmp/f'{code}.parquet').unlink()
                    sl=slice(offset,offset+train.height); offset+=train.height
                    x[sl]=train.select(columns).to_numpy(); y[sl]=train['target_log_rv'].to_numpy()
                x.flush()
                if offset != shape[0] or not np.isfinite(y).all(): raise ValueError('invalid concatenated training rows')
                estimator=Lasso(alpha=float(cfg['lasso_alpha']),tol=float(cfg['lasso_tol']),max_iter=int(cfg['lasso_max_iter']),copy_X=False)
                with warnings.catch_warnings(record=True) as notes:
                    warnings.simplefilter('always')
                    estimator.fit(x,y)
                fitted.append({'stocks':group,'coef':estimator.coef_.tolist(),'intercept':float(estimator.intercept_),
                    'n_iter':int(estimator.n_iter_),'dual_gap':float(estimator.dual_gap_),
                    'warnings':[str(note.message) for note in notes]})
                del x,y
                (tmp/'train.bin').unlink()
                for code in group:
                    frame=feature(code)
                    test=frame.filter(pl.col('trade_date')>=calendar[end])
                    if finish<len(calendar): test=test.filter(pl.col('trade_date')<calendar[finish])
                    if test.height!=ntest: raise ValueError('incomplete LASSO test window')
                    test=eligible(test,window,'test')
                    pred=estimator.predict(test.select(columns).to_numpy())
                    if not np.isfinite(pred).all(): raise ValueError('nonfinite LASSO predictions')
                    window_predictions.append(test.select('ts_code','trade_date','target_trade_date','session','time_block','target_log_rv').with_columns(pl.Series('prediction_log_rv',pred),pl.lit(window).alias('window')))
        predictions=pl.concat(window_predictions)
        atomic_parquet(predictions,window_root/'predictions.parquet')
        atomic_json({'models':fitted},window_root/'models.json')
        atomic_json(sample_audit[audit_start:],window_root/'sample_audit.json')
        audit={'window':window,'train_start':str(calendar[start]),'first_test_origin':str(calendar[end]),'train_rows_per_stock':ntrain,'test_rows_per_stock':ntest,'rows':predictions.height,
               'seconds':time.perf_counter()-window_started,
               'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               'output_hashes':{name:hashlib.sha256((window_root/name).read_bytes()).hexdigest() for name in ['predictions.parquet','models.json','sample_audit.json']}}
        atomic_json(audit,window_root/'complete.json')
        audits.append(audit); all_predictions.append(predictions)
        print(audit,flush=True)
    result=pl.concat(all_predictions).sort(['trade_date','ts_code','session','time_block'])
    if result.unique(['trade_date','ts_code','session','time_block']).height!=result.height: raise ValueError('duplicate predictions')
    for path,digest in hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest: raise ValueError(f'input changed during run: {path}')
    atomic_parquet(result,destination/'predictions.parquet')
    atomic_json(audits,destination/'window_audit.json')
    atomic_json({'zero_rv_policy':zero_policy,'zero_flag':'author_ffill_rv_equals_zero_before_clip_v1','author_deviation':zero_policy!='retain','splits':sample_audit},destination/'sample_audit.json')
    atomic_json({'model':'lasso','scheme':args.scheme,'horizon':horizon,'fixed_members':len(codes),'bounded':bounded,'rows':result.height,'windows':len(audits),
        'attempt_seconds':time.perf_counter()-started,'total_window_seconds':sum(w['seconds'] for w in audits),
        'peak_rss_bytes':max(w['peak_rss_bytes'] for w in audits),
        'author_parameters':{'alpha':cfg['lasso_alpha'],'tol':cfg['lasso_tol'],'rolling_days':cfg['lasso_train_days'],'update_days':cfg['lasso_update_days']},
        'preprocessing':'author full-sample clipping','zero_rv_policy':zero_policy,'author_deviation':zero_policy!='retain','content_hashes':hashes},destination/'manifest.json')
    atomic_json({'status':'complete','identity':identity},destination/'run.json')
    print({'rows':result.height,'seconds':time.perf_counter()-started},flush=True)


if __name__=='__main__': main()
