"""RU and annualized one-way exposure-change scenarios on matched predictions."""

import numpy as np
import polars as pl
from paired import OUT, CACHE, WORK, setup, ld, forecasts, checked_predictions
from report_fixed81_table3_utility import realized_utility
from report_industry_existing_robustness import (
    loss_matrices,
    bootstrap_statistics,
    inference,
    holm_adjust,
    checked_predictions as check_daily,
)
from intraday_volatility.linkage_report import weights

frozen = setup()
dates = np.array(frozen["calendar"], dtype="datetime64[D]")
summaries, tests, audit, stocks = [], [], [], []
local = CACHE / "local"


def measure(f, h, pool, name):
    f = f.sort(
        ["ts_code", "trade_date"] + (["session", "time_block"] if h != 240 else [])
    )
    assert f["ts_code"].n_unique() == pool and set(f["window"]) == set(range(5))
    assert set(f["ts_code"]) == set(frozen["members"][str(pool)])
    bins = 240 // h
    day = np.searchsorted(dates, f["trade_date"].to_numpy())
    slot = (
        0
        if bins == 1
        else f["time_block"].to_numpy()
        + (f["session"].to_numpy() == "PM") * (bins // 2)
    )
    idx = day * bins + slot
    np.testing.assert_array_equal(
        dates[(idx + 1) // bins], f["target_trade_date"].to_numpy()
    )
    annual = 252 * bins
    y = f["target_log_rv"].to_numpy()
    pred = f["prediction_log_rv"].to_numpy()
    ratio = np.exp((y - pred) * 0.5)
    ru = realized_utility(f)
    np.testing.assert_allclose(ru, 4 - 4 * (ratio - 1) ** 2, atol=1e-9)
    # SR/gamma = 0.20 annual risk budget. Compute changes only between adjacent eligible origins.
    w = 0.2 * np.exp(-pred / 2) / np.sqrt(annual)
    same = f["ts_code"].to_numpy()[1:] == f["ts_code"].to_numpy()[:-1]
    good = np.r_[False, same & (np.diff(idx) == 1)]
    delta = np.r_[0, abs(np.diff(w))]
    change = np.where(good, delta, 0.0)
    assert np.isfinite(w).all()
    data = f.with_columns(
        pl.Series("RU", ru),
        pl.Series("gross_weight", w),
        pl.Series("over_1_5_pct", 100.0 * (ratio > 1.5)),
        pl.Series("over_2_pct", 100.0 * (ratio > 2)),
        pl.Series("adjacent", good.astype(float)),
        pl.Series("delta", change),
    )
    by = data.group_by("ts_code").agg(
        pl.col(
            "qlike", "log_mse", "RU", "gross_weight", "over_1_5_pct", "over_2_pct"
        ).mean(),
        pl.len().alias("n"),
        pl.col("adjacent").sum(),
        (annual * pl.col("delta").sum() / pl.col("adjacent").sum()).alias(
            "annual_turnover"
        ),
    )
    assert by["adjacent"].min() > 0
    for bps in (5, 10):
        by = by.with_columns(
            (pl.col("RU") - pl.col("annual_turnover") * bps / 100).alias(f"RU_{bps}bp")
        )
    info = dict(pool=pool, h=h, model=name)
    stocks.extend(dict(**info, **r) for r in by.to_dicts())
    summaries.append(
        dict(
            **info,
            rows=f.height,
            adjacent_pairs=int(good.sum()),
            **by.drop("ts_code", "n", "adjacent").mean().row(0, named=True),
        )
    )
    d, s, n, v = loss_matrices(data, ["RU", "adjacent", "delta"])
    return d, s, n, v, annual


def paired(v, h, pool, pairs):
    for a, b in pairs:
        d, s, n, x, annual = v[a]
        d2, s2, n2, y, _ = v[b]
        assert (
            d == d2
            and s == s2
            and np.array_equal(n, n2)
            and np.array_equal(x["adjacent"], y["adjacent"])
        )
        wt = weights(tuple(d), 5)
        gross, gdraw = bootstrap_statistics(y["RU"] - x["RU"], n, wt)
        turn, tdraw = bootstrap_statistics(
            annual * (y["delta"] - x["delta"]), x["adjacent"], wt
        )
        for bps in (0, 5, 10):
            gain = gross - bps * turn / 100
            draws = gdraw - bps * tdraw / 100
            tests.append(
                dict(
                    pool=pool,
                    h=h,
                    base=a,
                    new=b,
                    bps=bps,
                    stocks_won=int((gain > 0).sum()),
                    **inference(gain.mean(), draws.mean(1)),
                )
            )


for pool in [81, 69]:
    v = {}
    ref = None
    for freq in (
        ["daily", "intraday10m", "intraday30m", "intraday60m"]
        if pool == 81
        else ["daily", "intraday60m"]
    ):
        for scheme in (
            ["ols_single", "lstm_universal", "lstm_augmented"]
            if pool == 81
            else ["B", "D"]
        ):
            if scheme == "ols_single" and freq != "daily":
                continue
            if pool == 81:
                model, kind = scheme.split("_")
                path = (
                    local
                    / f"experiments_fixed81_nextday/task={freq}2daily/model={model}/scheme={kind}/predictions.parquet"
                )
            else:
                path = (
                    local
                    / f"industry_core_frozen_v1/runs/task={freq}2daily/model=lstm/scheme={scheme}/seed=42/predictions.parquet"
                )
            frame = check_daily(pl.read_parquet(path), ref)
            if ref is None:
                ref = frame
            assert frame.height == {81: 87388, 69: 74428}[pool]
            key = scheme + "_" + freq
            v[key] = measure(frame, 240, pool, key)
    names = ["lstm_augmented", "lstm_universal"] if pool == 81 else ["B", "D"]
    paired(v, 240, pool, [(m + "_daily", m + "_intraday60m") for m in names])
    print("nextday", pool, flush=True)
for h in (30, 60):
    refs = [ld.get_panel(h, w, 69).reference() for w in range(5)]
    v = {}
    for a in ["OLS_market", "L0", "LQ", "LB", "MB", "MD", "MR", "MCplus", "B", "MIK"]:
        if a == "OLS_market":
            frames = [
                checked_predictions(
                    pl.read_parquet(WORK / f"ols/{h}/{w}.parquet").rename(
                        {"B": "prediction_log_rv"}
                    ),
                    refs[w],
                )
                for w in range(5)
            ]
        else:
            frames = forecasts(h, a, refs, audit)
        v[a] = measure(pl.concat(frames), h, 69, a)
    paired(v, h, 69, [("L0", "LQ"), ("MB", "MR"), ("MCplus", "B"), ("B", "MIK")])
    print("intraday", h, flush=True)
for bps in (0, 5, 10):
    for daily in (True, False):
        sub = [r for r in tests if r["bps"] == bps and (r["h"] == 240) == daily]
        holm_adjust(sub)
        for r in sub:
            r["family_size"] = len(sub)
for name, rows in [
    ("summary", summaries),
    ("paired", tests),
    ("stock", stocks),
    ("inventory", audit),
]:
    pl.DataFrame(rows).write_csv(OUT / f"A3_{name}.csv")
