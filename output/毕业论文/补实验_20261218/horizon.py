"""Paired 60m minus 30m relative gain. Share bootstrap date draws across resolutions."""

import numpy as np
import polars as pl
from paired import path, OUT, checked_predictions, aggregate, holm_adjust
from intraday_volatility.linkage_report import weights
from report_industry_existing_robustness import bootstrap_statistics, inference

data = {}
for h in (30, 60):
    cache = {}
    for a in ("MB", "MR"):
        frames = []
        for w in range(5):
            f = checked_predictions(pl.read_parquet(path(h, a, w)), cache.get(w))
            cache[w] = f
            frames.append(f)
        data[h, a] = aggregate(frames)
dates, codes, *_ = data[30, "MB"]
assert all((v[0], v[1]) == (dates, codes) for v in data.values())
out = []
for block in (5, 1, 10):
    wt = weights(dates, block)
    rows = []
    for m in ("qlike", "log_mse"):
        point, draws = {}, {}
        for h in [30, 60]:
            _, _, n, b, _ = data[h, "MB"]
            _, _, n2, c, _ = data[h, "MR"]
            assert np.array_equal(n, n2)
            by, x = bootstrap_statistics(b[m] - c[m], n, wt)
            base, y = bootstrap_statistics(b[m], n, wt)
            point[h] = 100 * by.mean() / base.mean()
            draws[h] = 100 * x.mean(1) / y.mean(1)
        rows.append(
            dict(
                metric=m,
                block=block,
                days=len(dates),
                pct30=point[30],
                pct60=point[60],
                **inference(point[60] - point[30], draws[60] - draws[30]),
            )
        )
    holm_adjust(rows)
    out.extend(rows)
pl.DataFrame(out).write_csv(OUT / "A2_horizon.csv")
