"""Table 3-1 and pool membership. All descriptive transforms are isolated from training."""

from pathlib import Path
import numpy as np
import polars as pl
from scipy.stats import skew, kurtosis
from prepare import BASE, OLD, SOURCE, read, pd
from restore import CACHE
from intraday_volatility.author_protocol import author_transform

OUT = Path(__file__).resolve().parent
local = CACHE / "local"
frozen = read(OLD / "freeze.json")
dates = np.array(frozen["calendar"], dtype="datetime64[D]")
assert len(dates) == 2101
members = {int(k): set(v) for k, v in frozen["members"].items()}
members[16] = set(
    pl.read_parquet(BASE / "table4_unseen_2021_expanded_60m/members.parquet")["ts_code"]
)
assert members[69] < members[81] and not members[16] & members[81]
for n, s in members.items():
    assert len(s) == n
cls = pl.read_csv(BASE / "industry_core_frozen_v1/classification.csv")
new = pl.read_csv(SOURCE / "table4_unseen_2021_expanded_60m/selected_stocks.csv")
assert set(cls["ts_code"]) == members[81] and set(new["ts_code"]) == members[16]
assert set(cls.filter(pl.col("industry_core_member"))["ts_code"]) == members[69]
cols = ["ts_code", "name", "industry", "market", "list_date"]
roster = pl.concat(
    [a.select(cols) for a in [cls, new]], how="vertical_relaxed"
).with_columns(
    *[
        pl.col("ts_code").is_in(sorted(members[n])).alias("pool_" + str(n))
        for n in members
    ]
)
roster.write_csv(OUT / "A1_members.csv")
sector = (
    roster.filter(pl.col("pool_81"))
    .group_by("industry")
    .agg(
        pl.len().alias("n81"),
        pl.col("pool_69").sum().alias("n69"),
        pl.col("name").sort().str.join("、").alias("stocks"),
    )
    .sort(["n81", "industry"], descending=[True, False])
)
assert sector.filter(pl.col("n69") >= 2).height == 15
sector.write_csv(OUT / "A1_industries.csv")
inv = read(BASE.parent / "inventory.json")["hashes"]
rows, coverage = [], []
for h in [240, 10, 30, 60]:
    bins = 240 // h
    arrays = {}
    for code in sorted(members[81] | members[16]):
        unseen = code in members[16]
        home = BASE if unseen else local
        paths = sorted(
            (home / "intervals_by_stock" / f"ts_code={code}").glob("*.parquet")
        )
        if unseen and h == 240:
            pd.verify_hashes({str(f): inv[str(f)] for f in paths})
        fr = (
            pl.scan_parquet(paths)
            .filter(pl.col("horizon_minutes") == (10 if h == 240 else h))
            .select(
                "trade_date",
                "session",
                "time_block",
                "structural_complete",
                "rv_1m",
                "n_adjacent_returns",
            )
            .collect()
            .sort("trade_date", "session", "time_block")
        )
        assert fr.height == fr["trade_date"].n_unique() * (24 if h == 240 else bins)
        if h == 240:
            fr = (
                fr.group_by("trade_date")
                .agg(pl.col("rv_1m", "n_adjacent_returns").sum())
                .sort("trade_date")
            )
            fr = fr.filter(pl.col("n_adjacent_returns") == 239)
        else:
            fr = fr.filter(pl.col("structural_complete"))
        day = np.searchsorted(dates, fr["trade_date"].to_numpy())
        np.testing.assert_array_equal(dates[day], fr["trade_date"].to_numpy())
        slot = (
            0
            if h == 240
            else fr["time_block"].to_numpy()
            + (fr["session"].to_numpy() == "PM") * (bins // 2)
        )
        idx = day * bins + slot
        assert np.all(np.diff(idx) > 0)
        begin = idx[0]
        raw = np.full(len(dates) * bins, np.nan)
        raw[idx] = fr["rv_1m"].to_numpy()
        raw = raw[begin:]
        filled, _ = author_transform(raw, clip=False)
        rv, _ = author_transform(raw, clip=True)
        assert np.isfinite(rv).all() and rv.min() >= 0
        y = np.log(rv + 1e-16)
        if not unseen:
            folder = (
                "observations_fixed81_daily"
                if h == 240
                else f"observations_fixed81_zero_flags/horizon={h}"
            )
            obs = pl.read_parquet(
                local / folder / f"stock={code}/observations.parquet"
            ).sort(["trade_date"] if h == 240 else ["trade_date", "slot"])
            np.testing.assert_allclose(
                y,
                obs["daily_log_rv" if h == 240 else "log_rv"].to_numpy(),
                atol=1e-10,
                rtol=0,
            )
            np.testing.assert_array_equal(
                filled == 0, obs["rv_zero_before_clip"].to_numpy()
            )
        coverage.append(
            dict(
                ts_code=code,
                h=h,
                start=str(dates[begin // bins]),
                end=str(dates[-1]),
                n=len(rv),
                filled=int(np.isnan(raw).sum()),
                zero_pre=int((filled == 0).sum()),
                zero_post=int((rv == 0).sum()),
            )
        )
        arrays[code] = (rv, y, filled, raw)
    for pool, codes in members.items():
        data = [arrays[c] for c in sorted(codes)]
        for j, name in enumerate(["RV", "log_RV"]):
            x = np.concatenate([d[j] for d in data])
            ac = [np.corrcoef(d[j][:-1], d[j][1:])[0, 1] for d in data]
            p5, med, p95 = np.quantile(x, [0.05, 0.5, 0.95])
            rows.append(
                dict(
                    pool=pool,
                    h=h,
                    variable=name,
                    n=len(x),
                    mean=x.mean(),
                    sd=x.std(ddof=1),
                    p05=p5,
                    median=med,
                    p95=p95,
                    skew=skew(x, bias=False),
                    excess_kurtosis=kurtosis(x, bias=False),
                    acf1_mean=np.mean(ac),
                    rv_zero_pre=sum((d[2] == 0).sum() for d in data) / len(x),
                    rv_zero_post=sum((d[0] == 0).sum() for d in data) / len(x),
                    fill_rate=sum(np.isnan(d[3]).sum() for d in data) / len(x),
                )
            )
    print(h, "verified", flush=True)
assert (
    len(rows) == 24
    and np.isfinite(pl.DataFrame(rows).drop("variable").to_numpy()).all()
)
pl.DataFrame(rows).write_csv(OUT / "A1_stats.csv")
pl.DataFrame(coverage).write_csv(OUT / "A1_coverage.csv")
