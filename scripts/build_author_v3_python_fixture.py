"""Independent NumPy oracle for the Rust v3 feature parity gate."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import polars as pl
from intraday_volatility.author_protocol import reference_features

p = argparse.ArgumentParser()
p.add_argument("--input", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
p.add_argument("--horizon", type=int, required=True); p.add_argument("--model", choices=["ols","lasso","har"], required=True)
p.add_argument("--scheme", choices=["single","universal","augmented"], default="universal")
a = p.parse_args()
f = pl.read_parquet(a.input).sort(["trade_date", "slot"])
x = reference_features(f["log_rv"].to_numpy(), f["market_log_rv"].to_numpy(), f["return"].to_numpy(), a.horizon, a.model, a.scheme == "augmented")
y = np.full(f.height, np.nan); y[:-1] = f["log_rv"].to_numpy()[1:]
# Match the author scripts: ffill is completed before target.shift(-1), so
# original source completeness is retained only as an audit column.
keep = np.isfinite(y) & np.isfinite(x).all(axis=1)
target_dates = np.empty(f.height, dtype=f["trade_date"].to_numpy().dtype)
target_dates[:-1] = f["trade_date"].to_numpy()[1:]
target_dates[-1] = f["trade_date"].to_numpy()[-1]
out = f.filter(pl.Series(keep)).select("trade_date","ts_code","session","time_block","is_member").with_columns(pl.Series("target_trade_date", target_dates[keep]), pl.Series("target_log_rv", y[keep]))
out = out.with_columns([pl.Series(f"f_{i:04}", x[keep, i]) for i in range(x.shape[1])])
a.output.parent.mkdir(parents=True, exist_ok=True); out.write_parquet(a.output, compression="zstd")
print({"rows": out.height, "features": x.shape[1]})
