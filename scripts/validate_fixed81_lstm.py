"""Independent NumPy lag oracle + restored-weight verification for fixed81 LSTM.

Does not import the production split, feature or normalization implementation.
Reads at most one stock's expanded matrix at a time; performs no training.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from intraday_volatility.fixed81_estimators import paper_lstm, require_mps
from intraday_volatility.fixed81_checkpoint import verify_window
from intraday_volatility.io import atomic_json


def oracle(stock, market, augmented, horizon=30):
    own=stock['log_rv'].to_numpy()
    p=20*(240//horizon)
    windows=np.lib.stride_tricks.sliding_window_view(own,p)[:-1]
    if augmented:
        other=np.lib.stride_tricks.sliding_window_view(market,p)[:-1]
        x=np.stack([windows,other],axis=2).reshape(len(windows),2*p)
    else: x=windows
    zero=stock['rv_zero_before_clip'].to_numpy()
    keys=stock.slice(p-1,stock.height-p).select('ts_code','trade_date','session','time_block').with_columns(
        pl.Series('target_trade_date',stock['trade_date'][p:]),
        pl.Series('target_log_rv',own[p:]),
        pl.Series('eligible',~zero[p-1:-1]&~zero[p:]))
    return x,keys


def main():
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('--config',type=Path,default=Path('configs/author_v3_mlp_mps.yaml'))
    p.add_argument('--allow-bounded',action='store_true')
    args=p.parse_args()
    cfg=yaml.safe_load(args.config.read_text()); root=args.config.resolve().parent.parent/cfg['artifact_root']
    manifest=json.loads((args.run/'manifest.json').read_text())
    if manifest['model']!='lstm' or manifest['refit'] or manifest['horizon'] not in (10,30,60): raise ValueError('wrong LSTM protocol')
    horizon=manifest['horizon']; bins=240//horizon
    sequence_layout=manifest.get('sequence_layout','block')
    if sequence_layout not in ('block','day'): raise ValueError('unknown LSTM sequence layout')
    base_channels=2 if manifest['scheme']=='augmented' else 1
    sequence_length=20*bins if sequence_layout=='block' else 20
    channels=base_channels if sequence_layout=='block' else bins*base_channels
    if manifest.get('sequence_length',sequence_length)!=sequence_length or manifest.get('channels',channels)!=channels:
        raise ValueError('manifest LSTM layout dimensions differ')
    if manifest['bounded'] and not args.allow_bounded: raise ValueError('not a full production run')
    if not manifest['bounded'] and (manifest['fixed_members']!=81 or manifest['windows']!=5): raise ValueError('incomplete full run')
    for name,expected in manifest['identity']['hashes'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected: raise ValueError('input version changed')
    assembled={row['window']:row for row in manifest.get('assembled_from_windows',[])}
    if assembled and sorted(assembled)!=list(range(5)): raise ValueError('incomplete assembled-window provenance')
    torch.set_num_threads(int(cfg['runtime']['threads']))
    device=require_mps()
    assert manifest['device']=='mps' and manifest['cpu_fallback'] is False
    all_codes=pl.read_parquet(root/'reference/fixed_universe/members.parquet')['ts_code'].sort().to_list()
    codes=all_codes[:manifest['fixed_members']]
    assert manifest['identity']['codes']==codes
    obs=root/cfg['fixed_observation_directory']/f'horizon={horizon}'
    market=pl.read_parquet(obs/'market_observations.parquet')['market_log_rv'].to_numpy()
    calendar=pl.read_parquet(root/'reference/trading_calendar.parquet').filter(pl.col('is_observed_market_day')).sort('trade_date')['trade_date'].to_list()
    predictions=pl.read_parquet(args.run/'predictions.parquet')
    key_columns=['ts_code','trade_date','session','time_block']
    assert predictions.height==predictions.unique(key_columns).height==manifest['rows']
    assert predictions['ts_code'].unique().sort().to_list()==codes
    audits=json.loads((args.run/'window_audit.json').read_text())
    samples=json.loads((args.run/'sample_audit.json').read_text())
    assert samples['zero_rv_policy']=='origin-and-target'
    assert len(audits)==manifest['windows']
    window_indices=manifest.get('window_indices',list(range(len(audits))))
    assert len(window_indices)==len(audits) and len(set(window_indices))==len(window_indices)
    expected_rows=[]; max_prediction_difference=0.; max_mean_difference=0.; max_variance_difference=0.
    for wi,audit in zip(window_indices,audits,strict=True):
        end=1020+250*wi; start=20; validation_start=end-250; finish=min(end+250,len(calendar))
        assert audit['window']==wi and audit['train_start']==str(calendar[start])
        assert audit['validation_start']==str(calendar[validation_start]) and audit['first_test_origin']==str(calendar[end])
        assert audit['train_rows_per_stock']==(validation_start-start)*bins
        assert audit['validation_rows_per_stock']==250*bins
        assert audit['test_rows_per_stock']==(finish-end)*bins-int(finish==len(calendar))
        window_root=args.run/f'window={wi}'; verify_window(window_root,audit['output_hashes'])
        if assembled and assembled[wi]['output_hashes']!=audit['output_hashes']:
            raise ValueError('assembled source hashes differ from copied window')
        stored=pl.read_parquet(window_root/'predictions.parquet')
        assert stored.sort(key_columns).equals(predictions.filter(pl.col('window')==wi).sort(key_columns))
        models=json.loads((window_root/'models.json').read_text())['models']
        assert sorted(c for m in models for c in m['stocks'])==codes
        assert len(models)==(len(codes) if manifest['scheme']=='single' else 1)
        for entry in models:
            checkpoints=entry['checkpoint_hashes']; assert len(checkpoints)==2
            for name,expected in checkpoints.items():
                assert hashlib.sha256((window_root/name).read_bytes()).hexdigest()==expected
            weight_file=next(window_root/name for name in checkpoints if name.endswith('/weights.pt'))
            stats_file=next(window_root/name for name in checkpoints if name.endswith('/normalization.npz'))
            stats=np.load(stats_file)
            width=2*20*bins if manifest['scheme']=='augmented' else 20*bins
            assert entry['feature_columns']==[f'f_{i:04}' for i in range(width)]
            assert entry.get('sequence_layout','block')==sequence_layout
            assert entry.get('sequence_length',sequence_length)==sequence_length and entry.get('channels',channels)==channels
            model=paper_lstm(sequence_length,channels).to(device)
            model.load_state_dict(torch.load(weight_file,map_location='cpu',weights_only=True)); model.eval()
            assert entry['training_audit']['device'].startswith('mps') and entry['training_audit']['cpu_fallback'] is False
            total_x=np.zeros(width); total_y=0.; nt=nv=0; validation_loss=0.

            def load(code):
                stock=pl.read_parquet(obs/f'stock={code}/observations.parquet')
                x,keys=oracle(stock,market,width==2*20*bins,horizon)
                position=np.arange(20*bins-1,stock.height-1)
                masks={}
                for split,left,right in [('train',start,validation_start),('validation',validation_start,end),('test',end,finish)]:
                    grid=(position>=left*bins)&(position<right*bins)
                    masks[split]=grid & keys['eligible'].to_numpy()
                return x,keys,masks

            for code in entry['stocks']:
                x,keys,masks=load(code)
                for split,left,right in [('train',start,validation_start),('validation',validation_start,end),('test',end,finish)]:
                    rows=[r for r in samples['splits'] if r['window']==wi and r['ts_code']==code and r['split']==split]
                    assert len(rows)==1
                    expected=(right-left)*bins-int(right==len(calendar))
                    assert rows[0]['grid_rows']==expected and rows[0]['retained']==int(masks[split].sum())
                    assert rows[0]['excluded']==expected-int(masks[split].sum())
                tx=x[masks['train']]; ty=keys['target_log_rv'].to_numpy()[masks['train']]
                total_x+=tx.sum(axis=0); total_y+=ty.sum(); nt+=len(ty)
                for split in ['validation','test']:
                    selected=keys.filter(pl.Series(masks[split])); values=x[masks[split]]; outputs=[]
                    with torch.no_grad():
                        for offset in range(0,len(values),1024):
                            z=(values[offset:offset+1024]-stats['x_mean'])/np.sqrt(stats['x_variance'])
                            outputs.append(model(torch.tensor(z,dtype=torch.float32,device=device)).view(-1).cpu().numpy().astype(np.float64))
                    scaled=np.concatenate(outputs)
                    if split=='validation':
                        target=(selected['target_log_rv'].to_numpy()-stats['y_mean'])/np.sqrt(stats['y_variance'])
                        validation_loss+=float(np.square(scaled-target).sum()); nv+=len(target)
                    else:
                        native=scaled*np.sqrt(stats['y_variance'])+stats['y_mean']
                        actual=stored.filter(pl.col('ts_code')==code).sort(key_columns)
                        expected=selected.drop('eligible').with_columns(pl.lit(wi).alias('window')).sort(key_columns)
                        assert actual.select(expected.columns).equals(expected)
                        np.testing.assert_allclose(native,actual['prediction_log_rv'].to_numpy(),rtol=1e-7,atol=1e-6)
                        max_prediction_difference=max(max_prediction_difference,float(np.max(np.abs(native-actual['prediction_log_rv'].to_numpy()))))
                        expected_rows.append(expected)
            mean=total_x/nt; ymean=total_y/nt
            variance=np.zeros(width); yvariance=0.
            for code in entry['stocks']:
                x,keys,masks=load(code); dx=x[masks['train']]-mean
                variance+=np.square(dx).sum(axis=0)
                yvariance+=np.square(keys['target_log_rv'].to_numpy()[masks['train']]-ymean).sum()
            variance/=nt; yvariance/=nt
            for actual,expected in [(stats['x_mean'],mean),(stats['x_variance'],variance),(stats['y_mean'],ymean),(stats['y_variance'],yvariance)]:
                np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-12)
            max_mean_difference=max(max_mean_difference,float(np.max(np.abs(stats['x_mean']-mean))))
            max_variance_difference=max(max_variance_difference,float(np.max(np.abs(stats['x_variance']-variance))))
            assert entry['training_rows']==nt and entry['validation_rows']==nv
            history=entry['training_audit']['epochs']
            assert [r['epoch'] for r in history]==list(range(len(history)))
            assert 1<=len(history)<=manifest['identity']['epochs']
            best=min(history,key=lambda row:row['validation_mse_standardized'])
            assert entry['training_audit']['best_epoch']==best['epoch'] and not entry['training_audit']['refit']
            np.testing.assert_allclose(validation_loss/nv,best['validation_mse_standardized'],rtol=1e-5,atol=1e-7)
    expected=pl.concat(expected_rows).sort(key_columns)
    assert predictions.select(expected.columns).sort(key_columns).equals(expected)
    delta=predictions['target_log_rv'].to_numpy()-predictions['prediction_log_rv'].to_numpy()
    with np.errstate(over='raise',invalid='raise'):
        qlike=np.expm1(delta)-delta; mse=delta**2
    assert np.isfinite(qlike).all() and np.isfinite(mse).all()
    losses=predictions.select('ts_code').with_columns(pl.Series('qlike',qlike),pl.Series('log_mse',mse)).group_by('ts_code').mean()
    report={'model':'lstm','scheme':manifest['scheme'],'rows':predictions.height,'stocks':len(codes),'windows':len(audits),
            'sequence_layout':sequence_layout,'sequence_length':sequence_length,'channels':channels,
            'independent_numpy_features':True,'restored_best_weights_verified':True,'all_split_masks_verified':True,
            'max_prediction_difference':max_prediction_difference,'max_mean_difference':max_mean_difference,
            'max_variance_difference':max_variance_difference,'stock_equal_qlike':losses['qlike'].mean(),
            'stock_equal_log_mse':losses['log_mse'].mean(),'zero_rv_policy':'origin-and-target',
            'retrospective_preprocessing':True,'author_deviation':True,'device':str(device),'cpu_fallback':False}
    atomic_json(report,args.run/'validation.json'); print(json.dumps(report))


if __name__=='__main__': main()
