"""Run real Rust debug code; compare author-style pandas shift/rolling arrays."""
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import polars as pl
import pytest

from intraday_volatility.author_protocol import har_windows


@pytest.mark.parametrize("model,augmented", [("ols",False),("ols",True),("lasso",False),("har",True)])
def test_rust_debug_matches_pandas_author_transform(tmp_path, model, augmented):
    binary = Path("rust/target/debug/intraday-vol-features-v3-rust").resolve()
    if not binary.exists(): pytest.fail("build debug Rust feature binary before running tests")
    n = 8*23
    rng = np.random.default_rng(42)
    own = rng.normal(-10,1,n); ret=rng.normal(0,.001,n); market=rng.normal(-11,.3,n)
    dates = pd.bdate_range("2020-01-01",periods=23).date.tolist()
    ix = np.arange(n)
    data = pl.DataFrame({"trade_date":[dates[i//8] for i in ix],"slot":ix%8,
        "ts_code":["TEST"]*n,"session":np.where(ix%8<4,"AM","PM"),"time_block":ix%4,
        "is_member":[True]*n,"is_observed":[True]*n,"log_rv":own,"return":ret})
    data.write_parquet(tmp_path/"stock.parquet")
    data.select("trade_date","slot").with_columns(pl.Series("market_log_rv",market)).write_parquet(tmp_path/"market.parquet")
    subprocess.run([str(binary),"--input",str(tmp_path/"stock.parquet"),"--market-input",str(tmp_path/"market.parquet"),"--output",str(tmp_path/"x.parquet"),"--horizon","30","--model",model,"--scheme","augmented" if augmented else "universal"],check=True,capture_output=True)
    if model == "har":
        columns = [own]
        for source in [own,market]:
            series = pd.Series(source)
            columns.extend(series.rolling(w).mean().to_numpy() for w in har_windows(30))
            columns.append(series.rolling(160).apply(lambda x: np.mean(x[::8]),raw=True).to_numpy())
        expected = np.column_stack(columns)
    else:
        channels = [own,ret] if model=="lasso" else [own,market] if augmented else [own]
        # Author preprocess concatenates shifts, reverses time and interleaves channels.
        expected = np.stack([pd.concat([pd.Series(v).shift(k) for k in range(160)],axis=1).iloc[:,::-1].to_numpy() for v in channels],axis=2).reshape(n,-1)
    actual = pl.read_parquet(tmp_path/"x.parquet")
    np.testing.assert_allclose(actual.select(sorted(c for c in actual.columns if c.startswith("f_"))).to_numpy(),expected[159:-1],rtol=1e-13,atol=1e-13)
    np.testing.assert_array_equal(actual["target_log_rv"].to_numpy(),own[160:])
