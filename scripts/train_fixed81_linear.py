"""Fixed81, Rust-featured, author-equation OLS/HAR runner.

This deliberately has no pool or membership flag input: the fixed member file
is the sole stock inventory, so a future/dynamic membership flag cannot leak
into a baseline fit.
"""
from __future__ import annotations
import argparse, json, shutil, subprocess, time
from pathlib import Path
import numpy as np
import polars as pl
import yaml

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, default=Path("configs/author_v3.yaml"))
p.add_argument("--model", choices=["ols", "har"], required=True)
p.add_argument("--scheme", choices=["single", "universal", "augmented"], required=True)
p.add_argument("--horizon", type=int, choices=[10, 30, 60], default=30)
p.add_argument("--max-windows", type=int)
p.add_argument("--max-stocks", type=int)
p.add_argument("--output-root", type=Path)
a = p.parse_args(); started = time.perf_counter()
cfg = yaml.safe_load(a.config.read_text()); root = Path(cfg["artifact_root"])
obs_root = root / "observations_fixed81" / f"horizon={a.horizon}"
obs_manifest = json.loads((obs_root / "manifest.json").read_text())
if (obs_manifest.get("asset") != "author_v3_fixed81_observations"
        or obs_manifest.get("config", {}).get("fixed_universe_id") != cfg["fixed_universe"]["id"]
        or obs_manifest.get("config", {}).get("horizon_minutes") != a.horizon):
    raise SystemExit("observation manifest is not the requested fixed81/horizon asset")
members = pl.read_parquet(root / "reference/fixed_universe/members.parquet").sort("ts_code")["ts_code"].to_list()
if len(members) != int(cfg["fixed_universe"]["expected_member_count"]):
    raise SystemExit("fixed member count differs from the configured baseline")
paths = [obs_root / f"stock={code}" / "observations.parquet" for code in members]
if any(not x.is_file() for x in paths) or sorted(x.parent.name[6:] for x in obs_root.glob("stock=*/observations.parquet")) != members:
    raise SystemExit("fixed81 observation inventory does not exactly match members.parquet")
if a.max_stocks is not None:
    if a.max_stocks < 1: raise SystemExit("--max-stocks must be positive")
    paths = paths[:a.max_stocks]
if a.max_windows is not None and a.max_windows < 1: raise SystemExit("--max-windows must be positive")
if a.scheme == "augmented" and a.model == "har": feature_scheme = "augmented"
elif a.scheme == "augmented": feature_scheme = "augmented"
else: feature_scheme = "universal"
binary = Path("rust/target/release/intraday-vol-features-v3-rust")
if not binary.is_file(): raise SystemExit(f"missing release Rust feature binary: {binary}")
market = obs_root / "market_observations.parquet"; tmp = Path("/private/tmp/fixed81-linear") / f"{a.model}-{a.scheme}-{a.horizon}"
if tmp.exists(): shutil.rmtree(tmp)
tmp.mkdir(parents=True)
calendar = pl.read_parquet(root / "reference/trading_calendar.parquet").filter(pl.col("is_observed_market_day")).sort("trade_date")["trade_date"].to_list()
initial, step = int(cfg["initial_train_days"]), int(cfg["update_days"])
def feature(path: Path) -> pl.DataFrame:
    dst = tmp / f"{path.parent.name}.parquet"
    subprocess.run([str(binary), "--input", str(path), "--market-input", str(market), "--output", str(dst), "--horizon", str(a.horizon), "--model", a.model, "--scheme", feature_scheme], check=True, capture_output=True)
    try: return pl.read_parquet(dst)
    finally: dst.unlink(missing_ok=True)
def take(frame, start, end): return frame.filter((pl.col("trade_date") >= start) & (pl.col("trade_date") < end))
out=[]
for window, end_i in enumerate(range(initial, len(calendar), step)):
    if a.max_windows is not None and window >= a.max_windows: break
    test_end_i=min(len(calendar), end_i+step); train_start, test_start=calendar[0], calendar[end_i]
    test_end=calendar[test_end_i] if test_end_i<len(calendar) else calendar[-1]
    if a.scheme in ("universal", "augmented"):
        xtx=xty=None; cols=None
        for path in paths:
            train=take(feature(path), train_start, test_start); cols=cols or sorted(x for x in train.columns if x.startswith("f_"))
            x=train.select(cols).to_numpy(); z=np.column_stack((np.ones(x.shape[0]),x)); y=train["target_log_rv"].to_numpy()
            xtx=z.T@z if xtx is None else xtx+z.T@z; xty=z.T@y if xty is None else xty+z.T@y
        beta=np.linalg.inv(xtx)@xty
        for path in paths:
            frame=feature(path); test=take(frame,test_start,test_end) if test_end_i<len(calendar) else frame.filter(pl.col("trade_date")>=test_start)
            x=test.select(cols).to_numpy(); pred=np.column_stack((np.ones(x.shape[0]),x))@beta
            out.append(test.select("trade_date","target_trade_date","ts_code","session","time_block","target_log_rv").with_columns(pl.lit(window).alias("window"),pl.Series("prediction_log_rv",pred)))
    else:
        for path in paths:
            frame=feature(path); train=take(frame,train_start,test_start); test=take(frame,test_start,test_end) if test_end_i<len(calendar) else frame.filter(pl.col("trade_date")>=test_start)
            cols=sorted(x for x in frame.columns if x.startswith("f_")); x=train.select(cols).to_numpy(); z=np.column_stack((np.ones(x.shape[0]),x)); beta=np.linalg.inv(z.T@z)@z.T@train["target_log_rv"].to_numpy(); pred=np.column_stack((np.ones(test.height),test.select(cols).to_numpy()))@beta
            out.append(test.select("trade_date","target_trade_date","ts_code","session","time_block","target_log_rv").with_columns(pl.lit(window).alias("window"),pl.Series("prediction_log_rv",pred)))
dest=a.output_root or root/"experiments_fixed81"/f"horizon={a.horizon}"/f"model={a.model}"/f"scheme={a.scheme}"
dest.mkdir(parents=True,exist_ok=False); result=pl.concat(out).sort(["trade_date","ts_code","session","time_block"]); result.write_parquet(dest/"predictions.parquet",compression="zstd")
(dest/"manifest.json").write_text(json.dumps({"model":a.model,"scheme":a.scheme,"horizon":a.horizon,"fixed_members":len(paths),"observation_manifest":obs_manifest,"rows":result.height,"windows":result["window"].n_unique(),"bounded":bool(a.max_windows or a.max_stocks),"seconds":time.perf_counter()-started},indent=2)+"\n")
shutil.rmtree(tmp); print({"rows":result.height,"windows":result["window"].n_unique(),"seconds":round(time.perf_counter()-started,2)})
