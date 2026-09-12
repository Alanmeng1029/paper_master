"""Independently audit Rust pre-clipping flags from raw interval shards."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

p = argparse.ArgumentParser()
p.add_argument('observations', type=Path)
p.add_argument('--root', type=Path, default=Path('artifacts/research_v3_author'))
p.add_argument('--pilot', action='store_true')
a = p.parse_args()
old = a.root/'observations_fixed81/horizon=30'
paths = sorted(a.observations.glob('stock=*/observations.parquet'))
members = pl.read_parquet(a.root/'reference/fixed_universe/members.parquet')['ts_code'].sort().to_list()
assert len(paths) == (1 if a.pilot else 81)
assert [p.parent.name[6:] for p in paths] == members[:len(paths)]
totals = dict(stocks=len(paths), zero_flags=0, ffilled_zero_flags=0,
              zeros_lifted_by_clip=0, first_train_excluded=0, test_excluded=0)
for path in paths:
    obs = pl.read_parquet(path)
    previous = pl.read_parquet(old/path.parent.name/path.name)
    assert obs.select(previous.columns).equals(previous), 'previous observations changed'
    code = path.parent.name[6:]
    raw = (pl.scan_parquet(str(a.root/f'intervals_by_stock/ts_code={code}/*.parquet'))
           .filter(pl.col('horizon_minutes') == 30)
           .select('trade_date','session','time_block','rv_1m','structural_complete').collect())
    keys = ['trade_date','session','time_block']
    assert raw.unique(keys).height == raw.height
    joined = obs.select(keys).join(raw,on=keys,how='left',maintain_order='left')
    filled = joined.select(pl.when(pl.col('structural_complete') & pl.col('rv_1m').is_finite())
                           .then(pl.col('rv_1m')).otherwise(None).forward_fill().alias('rv'))['rv'].to_numpy()
    zero = filled == 0
    np.testing.assert_array_equal(zero,obs['rv_zero_before_clip'].to_numpy())
    totals['zero_flags'] += int(zero.sum())
    totals['ffilled_zero_flags'] += int((zero & ~obs['is_observed'].to_numpy()).sum())
    totals['zeros_lifted_by_clip'] += int((zero & (obs['log_rv'].to_numpy() > np.log(1e-16))).sum())
    bad = zero[:-1] | zero[1:]
    totals['first_train_excluded'] += int(bad[20*8:1020*8].sum())
    totals['test_excluded'] += int(bad[1020*8:].sum())
if not a.pilot:
    assert pl.read_parquet(a.observations/'market_observations.parquet').equals(pl.read_parquet(old/'market_observations.parquet'))
totals['unchanged_existing_observations'] = True
totals['unchanged_fixed81_market'] = not a.pilot
(a.observations/'zero_flag_validation.json').write_text(json.dumps(totals,indent=2)+'\n')
print(json.dumps(totals))
