"""Validate complete revised fixed81 linear predictions and report equal-stock loss."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from intraday_volatility.io import atomic_json

p = argparse.ArgumentParser()
p.add_argument("run", type=Path)
p.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
p.add_argument("--allow-bounded", action="store_true")
a = p.parse_args()
manifest = json.loads((a.run / "manifest.json").read_text())
windows = json.loads((a.run / "window_audit.json").read_text())
frame = pl.read_parquet(a.run / "predictions.parquet")
if (manifest["bounded"] and not a.allow_bounded) or (not manifest['bounded'] and manifest["fixed_members"] != 81):
    raise ValueError("not a full fixed81 run")
keys = ["ts_code", "trade_date", "session", "time_block"]
assert frame.height == frame.unique(keys).height
assert frame["window"].n_unique() == len(windows)
assert frame["ts_code"].n_unique() == manifest['fixed_members']
lasso=manifest['model']=='lasso'
if not manifest['bounded']: assert len(windows) == (19 if lasso else 5)
assert windows[0]["train_rows_per_stock"] == (6400 if lasso else 8000)
sample_path=a.run/'sample_audit.json'
sample_audit=json.loads(sample_path.read_text()) if sample_path.exists() else None
policy=sample_audit['zero_rv_policy'] if sample_audit else 'retain'
cfg=yaml.safe_load(a.config.read_text())
calendar=pl.read_parquet(Path(cfg['artifact_root'])/'reference/trading_calendar.parquet').filter(pl.col('is_observed_market_day')).sort('trade_date')['trade_date'].to_list()
for i,w in enumerate(windows):
    end=20+int(cfg['initial_train_days'])+i*int(cfg['lasso_update_days'] if lasso else cfg['update_days'])
    start=end-int(cfg['lasso_train_days']) if lasso else 20
    finish=min(len(calendar),end+int(cfg['lasso_update_days'] if lasso else cfg['update_days']))
    assert w['window']==i and w['train_start']==str(calendar[start]) and w['first_test_origin']==str(calendar[end])
    assert w['train_rows_per_stock']==(end-start)*(240//manifest['horizon'])
    assert w['test_rows_per_stock']==(finish-end)*(240//manifest['horizon'])-int(finish==len(calendar))
if sample_audit:
    assert policy == cfg['zero_rv_policy']
    obs_root=Path(cfg['artifact_root'])/cfg['fixed_observation_directory']/f"horizon={manifest['horizon']}"
    expected_tests=[]
    # Independent NumPy/Python reconstruction from the unchanged observation
    # grid, not trusting the training runner's counts or eligibility column.
    for path in sorted(obs_root.glob('stock=*/observations.parquet'))[:manifest['fixed_members']]:
        obs=pl.read_parquet(path)
        zero=obs['rv_zero_before_clip'].to_numpy()
        pair=(~zero[:-1] & ~zero[1:]) if policy=='origin-and-target' else np.ones(len(zero)-1,dtype=bool)
        origins=obs.head(obs.height-1).with_columns(pl.Series('eligible',pair),
            pl.Series('target_trade_date',obs['trade_date'][1:]),pl.Series('target_log_rv',obs['log_rv'][1:]))
        for i,w in enumerate(windows):
            from datetime import date
            start=date.fromisoformat(w['train_start']); end=date.fromisoformat(w['first_test_origin'])
            train=origins.filter((pl.col('trade_date')>=start)&(pl.col('trade_date')<end))
            test=origins.filter(pl.col('trade_date')>=end)
            days=obs['trade_date'].unique(maintain_order=True).to_list()
            finish=days.index(end)+(w['test_rows_per_stock']+1)//(240//manifest['horizon'])
            if finish<len(days): test=test.filter(pl.col('trade_date')<days[finish])
            for split,part in [('train',train),('test',test)]:
                row=[r for r in sample_audit['splits'] if r['window']==w['window'] and r['split']==split and r['ts_code']==obs['ts_code'][0]]
                assert len(row)==1
                assert row[0]['grid_rows']==part.height
                assert row[0]['retained']==part['eligible'].sum()
                assert row[0]['excluded']==part.height-part['eligible'].sum()
            expected_tests.append(test.filter(pl.col('eligible')).select(keys+['target_trade_date','target_log_rv']).with_columns(pl.lit(w['window']).alias('window')))
    expected=pl.concat(expected_tests).sort(keys)
    actual=frame.select(expected.columns).sort(keys)
    assert actual.equals(expected), 'prediction keys/labels differ from independent zero-mask reconstruction'
for window in windows:
    subset = frame.filter(pl.col("window") == window["window"])
    counts = subset.group_by("ts_code").len()
    assert counts.height == manifest['fixed_members']
    if not sample_audit: assert counts["len"].to_list() == [window["test_rows_per_stock"]] * manifest['fixed_members']
delta = frame["target_log_rv"].to_numpy() - frame["prediction_log_rv"].to_numpy()
with np.errstate(over="raise", invalid="raise"):
    qlike = np.expm1(delta) - delta
    mse = delta ** 2
assert np.isfinite(qlike).all() and np.isfinite(mse).all()
stock_losses = frame.select("ts_code").with_columns(pl.Series("qlike", qlike), pl.Series("log_mse", mse)).group_by("ts_code").mean()
report = {"model": manifest["model"], "scheme": manifest["scheme"],
    "rows": frame.height, "stocks": manifest['fixed_members'], "windows":len(windows),
    "stock_equal_qlike":stock_losses["qlike"].mean(),
    "stock_equal_log_mse":stock_losses["log_mse"].mean(),
    "label_policy":"native author full-sample clipped log RV",
    "protocol":"800-day rolling fit, 60-day updates; shared first origin after warmup+1000 days" if lasso else "20 full warmup days then 1000 full fitting days",
    "retrospective_preprocessing":True,"zero_rv_policy":policy,
    "author_deviation":policy!='retain'}
atomic_json(report,a.run/"validation.json")
print(json.dumps(report,ensure_ascii=False))
