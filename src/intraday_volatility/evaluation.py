"""Paper §5.3 stock weights and Appendix C cross-sectional loss tests.

Key alignment is explicit: duplicates and inconsistent labels are errors.
Infinity in a loss is never silently dropped or winsorized.
"""
from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import norm

KEYS = ["trade_date", "ts_code", "session", "time_block", "origin_minute_index", "target_end_minute_index"]
GROUPS = ["pool", "horizon_minutes", "model", "scheme", "test_year"]


def add_losses(frame: pl.DataFrame) -> pl.DataFrame:
    d = pl.col("target_log_rv") - pl.col("prediction_log_rv")
    # exp(y - yhat) avoids the underflow of exp(y) / exp(yhat).
    return frame.with_columns(d.pow(2).alias("log_mse"), (d.exp() - d - 1).alias("qlike"))


def stock_equal_summary(frame: pl.DataFrame | pl.LazyFrame, groups: list[str] = GROUPS):
    return (frame.group_by(groups + ["ts_code"])
            .agg(pl.len().alias("n"), pl.col("log_mse").mean(), pl.col("qlike").mean())
            .group_by(groups).agg(pl.col("n").sum(), pl.len().alias("symbols"),
                                  pl.col("log_mse").mean(), pl.col("qlike").mean()))


def align_predictions(frames: dict[str, pl.DataFrame], *, intersection: bool = False) -> tuple[pl.DataFrame, dict]:
    if len(frames) < 2:
        raise ValueError("at least two models are required")
    joined = None
    counts = {}
    for name, frame in frames.items():
        if frame.unique(KEYS).height != frame.height:
            raise ValueError(f"duplicate prediction keys in {name}")
        counts[name] = frame.height
        columns = frame.select(KEYS + ["target_log_rv", "log_mse", "qlike"])
        columns = columns.rename({x: f"{name}__{x}" for x in ["target_log_rv", "log_mse", "qlike"]})
        joined = columns if joined is None else joined.join(columns, on=KEYS, how="inner", validate="1:1")
    assert joined is not None
    if not joined.height:
        raise ValueError("empty common sample")
    if not intersection and any(n != joined.height for n in counts.values()):
        raise ValueError("prediction keys differ; explicitly request an intersection for legacy data")
    labels = [f"{name}__target_log_rv" for name in frames]
    ref = joined[labels[0]].to_numpy()
    for name in labels[1:]:
        if not np.allclose(ref, joined[name].to_numpy(), rtol=1e-12, atol=1e-14):
            raise ValueError("target labels disagree on common keys")
    return joined.sort(KEYS), {"rows_before": counts, "common_rows": joined.height,
                               "dropped_rows": {k: n - joined.height for k, n in counts.items()}}


def daily_losses(aligned: pl.DataFrame, names: list[str], loss: str = "qlike") -> pl.DataFrame:
    columns = [f"{n}__{loss}" for n in names]
    # Within stock/day first, then equal stock weights, then a time series of days.
    return (aligned.group_by(["trade_date", "ts_code"]).agg(pl.col(columns).mean())
            .group_by("trade_date").agg(pl.col(columns).mean()).sort("trade_date"))


def dm_test(difference: np.ndarray, bandwidth: int = 5) -> dict:
    """Normal-asymptotic DM with Bartlett/Newey-West long-run variance."""
    x = np.asarray(difference, dtype=float)
    if x.ndim != 1 or x.size < 3 or not np.isfinite(x).all():
        raise ValueError("DM needs at least three finite dated losses")
    if bandwidth < 0:
        raise ValueError("negative bandwidth")
    centered = x - x.mean()
    lag = min(bandwidth, x.size - 1)
    variance = np.dot(centered, centered) / x.size
    for k in range(1, lag + 1):
        variance += 2 * (1 - k / (lag + 1)) * np.dot(centered[k:], centered[:-k]) / x.size
    if variance <= np.finfo(float).eps * max(1., float(np.mean(x*x))):
        return {"mean_difference": float(x.mean()), "dm_stat": None,
                "pvalue": 1. if np.all(x == 0) else None, "status": "degenerate_variance", "days": x.size}
    stat = float(x.mean() / np.sqrt(variance / x.size))
    return {"mean_difference": float(x.mean()), "dm_stat": stat,
            "pvalue": float(2 * norm.sf(abs(stat))), "days": x.size, "bandwidth": lag, "status": "ok"}


def block_bootstrap_ci(x: np.ndarray, block_length: int = 5, reps: int = 5000, seed: int = 42) -> list[float]:
    x = np.asarray(x, dtype=float)
    if not x.size or not np.isfinite(x).all() or block_length < 1 or reps < 1:
        raise ValueError("invalid bootstrap input")
    # Circular overlapping blocks, preserving fixed sample length in every draw.
    rng = np.random.default_rng(seed)
    draws = np.empty(reps)
    for i in range(reps):
        starts = rng.integers(0, x.size, int(np.ceil(x.size / block_length)))
        ix = ((starts[:, None] + np.arange(block_length)) % x.size).ravel()[:x.size]
        draws[i] = x[ix].mean()
    return np.quantile(draws, [.025, .975]).tolist()


def model_confidence_set(losses: np.ndarray, names: list[str], *, size=.05, reps=5000, block_size=5, seed=42) -> dict:
    from arch.bootstrap import MCS
    values = np.asarray(losses, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(names) or not np.isfinite(values).all():
        raise ValueError("MCS requires a finite T by K common-sample loss matrix")
    mcs = MCS(values, size=size, reps=reps, block_size=block_size, method="R", bootstrap="circular", seed=seed)
    mcs.compute()
    return {"included": [names[i] for i in mcs.included], "size": size,
            "pvalues": {names[int(i)]: float(v) for i, v in mcs.pvalues.iloc[:, 0].items()}}
