"""Freeze the independent 60-minute pooled-69 industry extension.

Member identities and classification are inherited from the completed 30m version.
Production Rust features are compared exactly with its legacy A/B interface.
"""
import json
from pathlib import Path
import subprocess
import polars as pl
from intraday_volatility.industry_core import CHANNELS, digest
from intraday_volatility.fixed81_industry import leave_one_out_industry_market
from intraday_volatility.fixed81_contract import validate_features
from intraday_volatility.io import atomic_json, atomic_parquet

VERSION='industry_core_60m_frozen_v1'

def main():
    project=Path(__file__).resolve().parent.parent
    root=project/'artifacts/research_v3_author'; dest=root/VERSION
    parent=root/'industry_core_frozen_v1'
    if (dest/'freeze.json').exists():
        frozen=json.loads((dest/'freeze.json').read_text())
        for key in ['hashes','output_hashes']:
            for path,value in frozen[key].items():
                if digest(path)!=value:raise ValueError(f'changed frozen file: {path}')
        print({'status':'verified_existing_freeze'},flush=True);return
    if dest.exists():raise ValueError('incomplete freeze: inspect before retry')
    old=json.loads((parent/'freeze.json').read_text())
    for name in ['members.parquet','classification.csv']:
        path=parent/name
        if digest(path)!=old['output_hashes'][str(path)]:raise ValueError('changed parent membership/classification')
    mapping=pl.read_parquet(parent/'members.parquet');codes=mapping['ts_code'].to_list()
    assert codes==old['training_members'] and len(codes)==69 and mapping['industry'].n_unique()==15
    calendar=pl.read_parquet(root/'reference/trading_calendar.parquet').filter('is_observed_market_day')['trade_date'].to_list()
    obs=root/'observations_fixed81_zero_flags/horizon=60'
    binary=project/'rust/target/release/intraday-vol-features-v3-rust'
    inputs=[Path(__file__).resolve(),project/'scripts/train_industry_core.py',project/'src/intraday_volatility/industry_core.py',project/'src/intraday_volatility/fixed81_industry.py',project/'rust/src/features_v3.rs',binary,project/'configs/author_v3_mlp_mps.yaml',parent/'freeze.json',parent/'members.parquet',parent/'classification.csv',root/'reference/trading_calendar.parquet',obs/'manifest.json',obs/'market_observations.parquet']
    inputs += [obs/f'stock={c}/observations.parquet' for c in codes]
    hashes={str(p):digest(p) for p in inputs}
    frames={c:pl.read_parquet(obs/f'stock={c}/observations.parquet') for c in codes}
    peers=leave_one_out_industry_market(frames,mapping)
    dest.mkdir();atomic_parquet(mapping,dest/'members.parquet');mapping.write_csv(dest/'members.csv')
    (dest/'classification.csv').write_bytes((parent/'classification.csv').read_bytes())
    outputs=[dest/'members.parquet',dest/'members.csv',dest/'classification.csv']
    for ci,c in enumerate(codes):
        peer=dest/f'loo60/stock={c}/observations.parquet';atomic_parquet(peers[c],peer);outputs.append(peer)
        invariant=None
        for scheme,names in CHANNELS.items():
            path=dest/f'features/task=60m/scheme={scheme}/stock={c}/rows.parquet';path.parent.mkdir(parents=True,exist_ok=True)
            cmd=[str(binary),'--input',str(obs/f'stock={c}/observations.parquet'),'--market-input',str(obs/'market_observations.parquet'),'--industry-input',str(peer),'--output',str(path),'--horizon','60','--model','ols','--zero-policy','origin-and-target']
            subprocess.run(cmd+['--channels',','.join(names)],check=True,capture_output=True)
            f=pl.read_parquet(path);validate_features(f,c,calendar,4,[f'f_{i:04}' for i in range(80*len(names))])
            current=f.select('ts_code','trade_date','target_trade_date','session','time_block','target_log_rv','sample_eligible')
            if invariant is not None and not current.equals(invariant):raise ValueError('scheme keys/labels/eligibility differ')
            invariant=current
            if scheme in ['A','B']:
                parity=dest/'parity.parquet';legacy=cmd.copy();legacy[legacy.index(str(path))]=str(parity)
                subprocess.run(legacy+['--scheme','universal' if scheme=='A' else 'augmented'],check=True,capture_output=True)
                if not pl.read_parquet(parity).equals(f):raise ValueError('legacy A/B parity failure')
                parity.unlink()
            outputs.append(path)
        print({'stock':c,'completed':ci+1,'total':69},flush=True)
    for path,value in hashes.items():
        if digest(path)!=value:raise ValueError('source changed during freeze')
    atomic_json({'version':VERSION,'training_members':codes,'pooling_scope':'pooled','market_members':81,'channels':CHANNELS,'sequence_layout':'block','sequence_length':80,'classification':old['classification'],'zero_policy':'origin-and-target','exploratory_test':True,'seed':42,'hashes':hashes,'output_hashes':{str(p):digest(p) for p in outputs},'features_verified':['all schemes same keys/labels/eligibility','legacy A/B exact parity','canonical causal grids'],'git_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()},dest/'freeze.json')
    print({'status':'M0_complete','root':str(dest)},flush=True)

if __name__=='__main__':main()
