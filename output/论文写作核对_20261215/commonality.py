"""Descriptive sensitivity of monthly commonality. Read archives without unpacking."""

import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import polars as pl

from compare_fixed81_daily_intraday_commonality import moving_block_mean_ci

here = Path(__file__).resolve().parent
reports = Path(
    "artifacts/research_v3_author/reports_current/commonality_daily_intraday"
)
original = pl.read_csv(reports / "monthly_commonality_panel.csv")
panels = {f: {} for f in ("daily", "10m", "30m", "60m")}
for group in ("observations_fixed81_daily", "observations_fixed81_zero_flags"):
    daily = group.endswith("daily")
    root = Path("artifacts/_archives_20261027")
    manifest = json.loads(
        (root / f"research_v3_author__{group}.manifest.json").read_text()
    )
    hashes = {r["path"]: r["sha256"] for r in manifest["files"]}
    with subprocess.Popen(
        ["zstd", "-dc", str(root / manifest["archive"]["archive"])],
        stdout=subprocess.PIPE,
    ) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=1024**2) as stream:
            for member in stream:
                if not member.name.endswith("/observations.parquet"):
                    continue
                data = stream.extractfile(member).read()
                assert hashlib.sha256(data).hexdigest() == hashes[member.name]
                freq = (
                    "daily"
                    if daily
                    else member.name.split("horizon=")[1].split("/")[0] + "m"
                )
                cols = ["trade_date", "ts_code"] + (
                    ["daily_rv"] if daily else ["slot", "log_rv"]
                )
                frame = pl.read_parquet(io.BytesIO(data), columns=cols)
                if daily:
                    frame = frame.with_columns(
                        pl.lit(0).alias("slot"), pl.col("daily_rv").alias("rv")
                    )
                else:
                    frame = frame.with_columns(pl.col("log_rv").exp().alias("rv"))
                code = frame["ts_code"][0]
                assert frame["ts_code"].n_unique() == 1 and code not in panels[freq]
                frame = frame.sort(["trade_date", "slot"])
                n = 1 if daily else 240 // int(freq[:-1])
                if not panels[freq]:
                    dates = frame["trade_date"].unique().sort().to_numpy()
                    assert len(dates) == 2101
                    if daily:
                        calendar = dates
                    assert np.array_equal(dates, calendar)
                assert np.array_equal(
                    frame["trade_date"].to_numpy(), np.repeat(calendar, n)
                )
                assert np.array_equal(
                    frame["slot"].to_numpy(), np.tile(np.arange(n), len(calendar))
                )
                panels[freq][code] = frame["rv"].to_numpy().reshape(-1, n)
        while proc.stdout.read(1024**2):
            pass
        assert proc.wait() == 0


def adjusted(y, x, df):
    # y and x are centered within the relevant groups. df is residual
    # degrees of freedom before adding the one market regressor.
    xx, yy = (x * x).sum(axis=0), (y * y).sum(axis=0)
    valid = (xx > np.finfo(float).eps) & (yy > np.finfo(float).eps)
    r2 = (x * y).sum(axis=0) ** 2 / np.where(valid, xx * yy, 1.0)
    return np.where(valid, 1 - (1 - r2) * df / (df - 1), np.nan)


months = calendar.astype("datetime64[M]").astype(str)
rows = []
for freq, panel in panels.items():
    assert len(panel) == 81 and panel.keys() == panels["daily"].keys()
    v = np.stack([panel[s] for s in sorted(panel)], axis=2)
    assert np.isfinite(v).all()
    for month in np.unique(months):
        y = v[months == month]
        days, slots, _ = y.shape
        for market in ("inclusive", "leave_one_out"):
            total = y.sum(axis=2, keepdims=True)
            x = total / 81 if market == "inclusive" else (total - y) / 80
            u, w = (a - a.mean(axis=(0, 1), keepdims=True) for a in (y, x))
            scores = {
                "pooled": adjusted(
                    u.reshape(days * slots, -1),
                    w.reshape(days * slots, -1),
                    days * slots - 1,
                )
            }
            if freq != "daily":
                u, w = (a - a.mean(axis=0, keepdims=True) for a in (y, x))
                scores["slot_fixed_effects"] = adjusted(
                    u.reshape(days * slots, -1),
                    w.reshape(days * slots, -1),
                    slots * (days - 1),
                )
                scores["separate_slots"] = adjusted(u, w, days - 1)
            for spec, score in scores.items():
                # Slot regressions first average across eligible stocks, then across slots.
                rows.append(
                    dict(
                        frequency=freq,
                        period=month,
                        market=market,
                        spec=spec,
                        mean_adj_r2=float(np.nanmean(score, axis=-1).mean()),
                        valid=int(np.isfinite(score).sum()),
                        cells=score.size,
                    )
                )
frame = pl.DataFrame(rows)
check = frame.filter(
    (pl.col("market") == "inclusive") & (pl.col("spec") == "pooled")
).join(original, on=["frequency", "period"], validate="1:1")
assert (
    check.height == 416
    and (check["mean_adj_r2"] - check["stock_equal_adjusted_r_squared"]).abs().max()
    < 1e-10
)
assert (check["stock_count"] == check["valid"]).all()
result = []
for (freq, market, spec), g in frame.group_by(
    ["frequency", "market", "spec"], maintain_order=True
):
    base = frame.filter(
        (pl.col("frequency") == "daily") & (pl.col("market") == market)
    ).sort("period")
    g = g.sort("period")
    assert g.height == 104 and g["period"].equals(base["period"])
    a = g["mean_adj_r2"].to_numpy()
    delta = a - base["mean_adj_r2"].to_numpy()
    low, high = moving_block_mean_ci(delta)
    result.append(
        dict(
            frequency=freq,
            market=market,
            spec=spec,
            adj_r2=a.mean(),
            monthly_sd=a.std(ddof=1),
            difference=delta.mean(),
            ci_low=low,
            ci_high=high,
            valid=g["valid"].sum(),
            cells=g["cells"].sum(),
        )
    )
frame.write_csv(here / "monthly.csv")
pl.DataFrame(result).write_csv(here / "commonality.csv")
