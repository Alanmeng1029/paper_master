"""Verify Colab 30m tuned tree results from the local prediction cache and frozen input universe."""

from pathlib import Path
import sys, json, hashlib
import pandas as pd
import numpy as np, polars as pl

BASE = Path(__file__).resolve().parents[1]
root = BASE.parents[1]
sys.path[:0] = [
    str(root / "src"),
    str(root / "scripts"),
    str(root / "output/本地补实验_20261217"),
]
from slot_ols import setup, ld, WORK
from intraday_volatility.postdefense_train import checked_predictions
from intraday_volatility.linkage_report import aggregate, compare

setup()
d = BASE / "inputs"
source = WORK / "tree30"
s = pd.read_csv(d / "tree_summary.csv").set_index("arm")
tests = pd.read_csv(d / "tree_tests.csv")
sta = pd.read_csv(d / "tree_stocks.csv")
v = {}
audit = []
for model in ("XS", "XU"):
    frames = []
    for w in range(5):
        p = ld.get_panel(30, w, 81)
        path = source / f"{model}{w}.parquet"
        f = checked_predictions(pl.read_parquet(path), p.reference())
        audit.append(
            dict(
                arm=model,
                w=w,
                rows=f.height,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
        frames.append(f)
    v[model] = aggregate(frames)
    dates, codes, n, V, win = v[model]
    assert n.sum() == 696314
    for metric in ["qlike", "log_mse"]:
        stock = V[metric].sum(0) / n.sum(0)
        np.testing.assert_allclose(
            stock,
            sta[sta.arm == model].set_index("ts_code").loc[codes, metric].values,
            atol=1e-11,
            rtol=0,
        )
        assert abs(stock.mean() - s.at[model, metric]) < 1e-12
    np.testing.assert_allclose(
        win,
        s.loc[model, [f"w{w}_qlike" for w in range(5)]].values.astype(float),
        atol=1e-11,
        rtol=0,
    )
for row in compare(v["XS"], v["XU"], {}):
    t = tests[
        (tests.metric == row["metric"]) & (tests.block_days == row["block_days"])
    ].iloc[0]
    for k in [
        "ci_low",
        "ci_high",
        "p_raw",
        "relative_pct",
        "improvement",
        "qlike_windows_won",
        "stocks_won",
    ]:
        assert abs(t[k] - row[k]) < 1e-10
pd.DataFrame(audit).to_csv(d / "tree_check.csv", index=False)
print(
    "30m tree validated. 10 prediction files, labels, window means and 6 tests agree."
)
