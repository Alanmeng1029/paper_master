"""M0: immutable protocol, mapping, source hashes and preflight feature caches."""
import json
import subprocess
from pathlib import Path
import numpy as np
import polars as pl
import yaml
from intraday_volatility.industry_core import CHANNELS, VERSION, digest, nextday_channels
from intraday_volatility.fixed81_industry import load_industry_mapping, leave_one_out_industry_market
from intraday_volatility.fixed81_nextday import build_nextday_rows
from intraday_volatility.fixed81_contract import validate_features
from intraday_volatility.io import atomic_json, atomic_parquet

project=Path(__file__).resolve().parent.parent
root=project/'artifacts/research_v3_author'
dest=root/VERSION
config=project/'configs/author_v3_mlp_mps.yaml'
cfg=yaml.safe_load(config.read_text())
assert cfg['zero_rv_policy']=='origin-and-target'
if (dest/'freeze.json').exists():
    frozen=json.loads((dest/'freeze.json').read_text())
    for path,value in frozen['hashes'].items():
        if digest(path)!=value: raise ValueError(f'changed frozen source: {path}')
    print({'status':'verified_existing_freeze','root':str(dest)},flush=True)
    raise SystemExit()
if dest.exists(): raise ValueError('incomplete freeze; inspect it and use a new version')
mapping=load_industry_mapping(root)
assert mapping.height==69 and mapping['industry'].n_unique()==15
codes=mapping['ts_code'].to_list()
profile=pl.read_csv(root/'reports_current/sample_heterogeneity_30m/stock_profile.csv')
profile=profile.join(mapping.select('ts_code').with_columns(pl.lit(True).alias('industry_core_member')),on='ts_code',how='left').with_columns(pl.col('industry_core_member').fill_null(False))
dest.mkdir()
atomic_parquet(mapping,dest/'members.parquet'); mapping.write_csv(dest/'members.csv');profile.write_csv(dest/'classification.csv')
calendar=pl.read_parquet(root/'reference/trading_calendar.parquet').filter('is_observed_market_day')['trade_date'].to_list()
binary=project/'rust/target/release/intraday-vol-features-v3-rust'
inputs=[config,binary,Path(__file__).resolve(),project/'src/intraday_volatility/industry_core.py',project/'rust/src/features_v3.rs',
 root/'reference/instruments.parquet',root/'reference/fixed_universe/members.parquet',root/'reference/trading_calendar.parquet']
outputs=[dest/'members.parquet',dest/'members.csv',dest/'classification.csv']
# Validate LOO from the observations, rather than trusting previously named files.
for horizon in [30,60,240]:
    obs=root/(f'observations_fixed81_zero_flags/horizon={horizon}' if horizon!=240 else 'observations_fixed81_daily')
    frames={c:pl.read_parquet(obs/f'stock={c}/observations.parquet') for c in codes}
    inputs += [obs/'manifest.json',obs/'market_observations.parquet',*[obs/f'stock={c}/observations.parquet' for c in codes]]
    if horizon==240:
        daily_frames=frames
        adapted={c:f.rename({'daily_log_rv':'log_rv'}).with_columns(pl.lit(0).alias('slot'),pl.lit('DAY').alias('session'),pl.lit(0).alias('time_block')) for c,f in frames.items()}
        loo=leave_one_out_industry_market(adapted,mapping)
        daily_peer={c:f.select('trade_date',pl.col('market_log_rv').alias('market_daily_log_rv')) for c,f in loo.items()}
    else:
        loo=leave_one_out_industry_market(frames,mapping)
        if horizon==60: intraday_frames=frames; intraday_peer=loo
        if horizon==30:
            for c in codes:
                peer_path=dest/f'loo30/stock={c}/observations.parquet';atomic_parquet(loo[c],peer_path);outputs.append(peer_path)
                legacy=None
                for scheme,names in CHANNELS.items():
                    output=dest/f'features/task=30m/scheme={scheme}/stock={c}/rows.parquet'
                    output.parent.mkdir(parents=True,exist_ok=True)
                    cmd=[str(binary),'--input',str(obs/f'stock={c}/observations.parquet'),'--market-input',str(obs/'market_observations.parquet'),'--industry-input',str(peer_path),'--channels',','.join(names),'--output',str(output),'--horizon','30','--model','ols','--zero-policy','origin-and-target']
                    subprocess.run(cmd,check=True,capture_output=True)
                    f=pl.read_parquet(output);columns=[f'f_{i:04}' for i in range(160*len(names))]
                    validate_features(f,c,calendar,8,columns)
                    if legacy is None:legacy=f.select('trade_date','target_trade_date','target_log_rv','sample_eligible')
                    elif not f.select(legacy.columns).equals(legacy):raise ValueError('four-way eligibility changed')
                    if scheme in ['A','B']:
                        old=dest/'parity.parquet'
                        subprocess.run([str(binary),'--input',str(obs/f'stock={c}/observations.parquet'),'--market-input',str(obs/'market_observations.parquet'),'--output',str(old),'--horizon','30','--model','ols','--scheme','universal' if scheme=='A' else 'augmented','--zero-policy','origin-and-target'],check=True,capture_output=True)
                        if not pl.read_parquet(old).equals(f):raise ValueError('legacy A/B feature parity failed')
                        old.unlink()
                    outputs.append(output)
            print({'status':'30m_features_validated','stocks':69,'schemes':5},flush=True)
for task,horizon in [('daily2daily',None),('intraday60m2daily',60)]:
    original=root/f'nextday_fixed81/task={task}'
    inputs += [original/'manifest.json',original/'validation.json']
    for c in codes:
        path=original/f'stock={c}/rows.parquet';inputs.append(path);f=pl.read_parquet(path)
        peer=build_nextday_rows(daily_frames[c],daily_peer[c],intraday=intraday_frames[c] if horizon else None,market_intraday=intraday_peer[c] if horizon else None,horizon=horizon)
        for scheme in ['B','D','E']:
            extended,seq,channels=nextday_channels(f,peer,scheme)
            path=dest/f'features/task={task}/scheme={scheme}/stock={c}/rows.parquet'
            atomic_parquet(extended,path);outputs.append(path)
    print({'status':'nextday_features_validated','task':task,'stocks':69},flush=True)
# Use existing source-backed exploratory analysis without retraining or changing its weights.
prior=root/'reports_current/sample_heterogeneity_30m'
for name in ['selection_composition.csv','top100_selection.csv','stock_paired_improvement.csv','group_improvement_ci.csv','group_contrast_ci.csv','stock_window_improvement.csv','leave_one_stock.csv','leave_one_industry.csv','stock_tail_quality.csv','manifest.json']:
    path=prior/name;inputs.append(path)
    target=dest/'stage_a'/name;target.parent.mkdir(exist_ok=True);target.write_bytes(path.read_bytes());outputs.append(target)
atomic_json({'version':VERSION,'training_members':codes,'pooling_scope':'pooled','market_members':81,'channels':CHANNELS,
 'classification':'static reference/instruments.parquet industry field; level and historical validity unverified; retrospective only',
 'zero_policy':'origin-and-target','exploratory_test':True,'bootstrap':{'blocks':[5,1,10],'replicates':5000,'stock_equal':True},
 'hashes':{str(p):digest(p) for p in inputs},'output_hashes':{str(p):digest(p) for p in outputs},
 'features_verified':['four-way labels/eligibility','legacy A/B exact parity','canonical causal feature grids','nextday label/eligibility parity'],
 'git_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()},dest/'freeze.json')
print({'status':'M0_complete','root':str(dest)},flush=True)
