"""Training-clock contract for the fixed A-share adaptation.

The author starts at a fixed external date and slices 1000*bins already valid
feature rows. Here the first 20 complete days are reserved as predictor history
before counting 1000 full fitting days. A sample is indexed by forecast origin;
the last training target is known at the first test origin (author convention).
"""
from __future__ import annotations

import numpy as np
import polars as pl


def fitting_windows(n_days: int, initial: int = 1000, step: int = 250, warmup: int = 20):
    if min(initial, step, warmup) < 1:
        raise ValueError("positive initial, step and warmup required")
    if n_days <= warmup + initial:
        raise ValueError("not enough dates for warmup, full fit and OOS")
    for end in range(warmup + initial, n_days, step):
        yield warmup, end, min(end + step, n_days)


def validate_features(frame: pl.DataFrame, code: str, calendar: list, bins: int, columns: list[str]):
    """Reject removed, reordered or cross-stock rows, including missing full days."""
    if frame.is_empty() or frame["ts_code"].unique().to_list() != [code]:
        raise ValueError(f"not a single-stock feature batch: {code}")
    warmup_bins = bins * 20 - 1
    end = len(calendar) * bins - 1
    index = np.arange(warmup_bins, end)
    expected_day = np.asarray(calendar, dtype="datetime64[D]")[index // bins]
    expected_target = np.asarray(calendar, dtype="datetime64[D]")[(index + 1) // bins]
    slots = index % bins
    if (frame.height != len(index)
            or not np.array_equal(frame["trade_date"].to_numpy(), expected_day)
            or not np.array_equal(frame["target_trade_date"].to_numpy(), expected_target)
            or not np.array_equal(frame["time_block"].to_numpy(), slots % (bins // 2))
            or not np.array_equal(frame["session"].to_numpy(), np.where(slots < bins // 2, "AM", "PM"))):
        raise ValueError(f"feature or target grid mismatch for {code}")
    if not np.isfinite(frame.select(columns + ["target_log_rv"]).to_numpy()).all():
        raise ValueError(f"nonfinite features/targets for {code}")
