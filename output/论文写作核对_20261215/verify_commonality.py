"""Cross-check each inclusive-market monthly estimate using direct regressions."""

import numpy as np
import polars as pl
from commonality import panels, months, frame
from generate_fixed81_commonality import adjusted_r_squared

for freq in ("10m", "30m", "60m"):
    v = np.stack([panels[freq][s] for s in sorted(panels[freq])], axis=2)
    for month in np.unique(months):
        yy = v[months == month]
        days, nslots, nstocks = yy.shape
        xx = yy.mean(axis=2)
        slot_scores = [
            adjusted_r_squared(yy[:, s, j], xx[:, s])[0]
            for s in range(nslots)
            for j in range(nstocks)
        ]
        expected = frame.filter(
            (pl.col("market") == "inclusive")
            & (pl.col("period") == month)
            & (pl.col("frequency") == freq)
        )
        assert (
            abs(
                np.mean(slot_scores)
                - expected.filter(pl.col("spec") == "separate_slots")["mean_adj_r2"][0]
            )
            < 1e-11
        )
        dummies = np.tile(np.eye(nslots), (days, 1))
        regressors = np.column_stack((dummies, xx.ravel()))
        target = yy.reshape(-1, nstocks)
        residuals = [
            np.sum(
                (target - X @ np.linalg.lstsq(X, target, rcond=None)[0]) ** 2, axis=0
            )
            for X in (dummies, regressors)
        ]
        partial = 1 - (residuals[1] / (len(target) - nslots - 1)) / (
            residuals[0] / (len(target) - nslots)
        )
        assert (
            abs(
                np.mean(partial)
                - expected.filter(pl.col("spec") == "slot_fixed_effects")[
                    "mean_adj_r2"
                ][0]
            )
            < 1e-10
        )
    print(freq, "project adjusted_r_squared and dummy OLS checked for all 104 months")
