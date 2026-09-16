"""Leakage-audited inputs for Daily2Daily and Intraday2Daily forecasting.

Rows are indexed by the close-of-day forecast origin ``t`` and always target
the *next* complete trading day ``t + 1``.  Intraday2Daily replaces only the
most recent daily RV with the non-overlapping intraday RV vector from day t.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import polars as pl


def nextday_fitting_windows(
    n_days: int, *, initial: int = 1000, step: int = 250, warmup: int = 20,
    validation_days: int = 0,
) -> Iterator[dict[str, int]]:
    """Yield origin-date windows with an embargo before each OOS segment.

    The day immediately before an OOS origin is excluded from fitting because
    its target is the first OOS origin.  This enforces the plan's requirement
    that all fitted labels are observed strictly before the test period.
    """
    if min(initial, step, warmup) < 1 or validation_days < 0:
        raise ValueError("invalid next-day window parameters")
    # A valid origin needs a next-day target, hence n_days - 1 is exclusive.
    first_origin = warmup - 1
    for test_start in range(warmup + initial, n_days - 1, step):
        valid_end = test_start - 1
        train_end = valid_end - validation_days
        if train_end <= first_origin:
            raise ValueError("insufficient fitting history after next-day embargo")
        test_end = min(n_days - 1, test_start + step)
        yield {
            "train_start": first_origin,
            "train_end": train_end,
            "validation_start": train_end,
            "validation_end": valid_end,
            "embargo_origin": test_start - 1,
            "test_start": test_start,
            "test_end": test_end,
        }


def nextday_lasso_windows(
    n_days: int, *, initial: int = 1000, step: int = 60, warmup: int = 20,
    train_days: int = 800,
) -> Iterator[dict[str, int]]:
    """Yield the author's rolling-800/update-60 LASSO schedule with embargo."""
    if min(initial, step, warmup, train_days) < 1:
        raise ValueError("invalid next-day LASSO window parameters")
    first_origin = warmup - 1
    for test_start in range(warmup + initial, n_days - 1, step):
        train_end = test_start - 1
        train_start = train_end - train_days
        if train_start < first_origin:
            raise ValueError("insufficient rolling LASSO history")
        yield {
            "train_start": train_start,
            "train_end": train_end,
            "validation_start": train_end,
            "validation_end": train_end,
            "embargo_origin": test_start - 1,
            "test_start": test_start,
            "test_end": min(n_days - 1, test_start + step),
        }


def _require_single_stock(daily: pl.DataFrame) -> str:
    required = {"trade_date", "ts_code", "daily_log_rv", "rv_zero_before_clip"}
    missing = required.difference(daily.columns)
    if missing:
        raise ValueError(f"daily data missing columns: {sorted(missing)}")
    codes = daily["ts_code"].unique().to_list()
    if len(codes) != 1:
        raise ValueError("next-day rows require exactly one stock")
    return codes[0]


def _daily_arrays(daily: pl.DataFrame, market_daily: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
    market_required = {"trade_date", "market_daily_log_rv"}
    missing = market_required.difference(market_daily.columns)
    if missing:
        raise ValueError(f"daily market data missing columns: {sorted(missing)}")
    own = daily.sort("trade_date")
    market = market_daily.sort("trade_date")
    if not own.select("trade_date").equals(market.select("trade_date")):
        raise ValueError("stock and market daily calendars differ")
    values = own["daily_log_rv"].to_numpy()
    market_values = market["market_daily_log_rv"].to_numpy()
    zero = own["rv_zero_before_clip"].to_numpy()
    if not np.isfinite(values).all() or not np.isfinite(market_values).all():
        raise ValueError("nonfinite daily labels")
    return values, market_values, zero, own["trade_date"].to_numpy(), own["trade_date"].to_list()


def _intraday_matrix(
    frame: pl.DataFrame, dates: list, value_column: str, bins: int, name: str
) -> np.ndarray:
    required = {"trade_date", "slot", value_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} intraday data missing columns: {sorted(missing)}")
    selected = frame.select("trade_date", "slot", value_column).sort(["trade_date", "slot"])
    expected_dates = np.repeat(np.asarray(dates), bins)
    expected_slots = np.tile(np.arange(bins), len(dates))
    if (selected.height != len(expected_dates)
            or not np.array_equal(selected["trade_date"].to_numpy(), expected_dates)
            or not np.array_equal(selected["slot"].to_numpy(), expected_slots)):
        raise ValueError(f"{name} intraday grid is incomplete or reordered")
    values = selected[value_column].to_numpy().reshape(len(dates), bins)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} intraday values are nonfinite")
    return values


def build_nextday_rows(
    daily: pl.DataFrame,
    market_daily: pl.DataFrame,
    *,
    intraday: pl.DataFrame | None = None,
    market_intraday: pl.DataFrame | None = None,
    horizon: int | None = None,
    lag_days: int = 20,
) -> pl.DataFrame:
    """Return complete origin rows under the single next-day-label contract.

    ``horizon=None`` produces Daily2Daily predictors.  For Intraday2Daily,
    each row has 19 historical daily values followed by all of day t's
    non-overlapping intraday values.  Own and inclusive-market channels are
    both retained; model runners choose Single, Universal, or Augmented.
    """
    if lag_days != 20:
        raise ValueError("the formal next-day protocol fixes 20 daily lags")
    code = _require_single_stock(daily)
    own, market, zero, _, dates = _daily_arrays(daily, market_daily)
    if len(dates) <= lag_days:
        raise ValueError("not enough daily history for next-day rows")
    is_intraday = horizon is not None
    if is_intraday:
        if horizon not in (10, 30, 60) or intraday is None or market_intraday is None:
            raise ValueError("Intraday2Daily requires 10/30/60-minute own and market inputs")
        bins = 240 // horizon
        own_intraday = _intraday_matrix(intraday, dates, "log_rv", bins, "stock")
        market_intraday_values = _intraday_matrix(
            market_intraday, dates, "market_log_rv", bins, "market"
        )
    rows: list[dict[str, object]] = []
    for origin in range(lag_days - 1, len(dates) - 1):
        row: dict[str, object] = {
            "trade_date": dates[origin],
            "target_trade_date": dates[origin + 1],
            "ts_code": code,
            "target_daily_log_rv": float(own[origin + 1]),
            # Zero filtering is invariant across input frequencies: it uses
            # only the current and target *daily* RVs.
            "sample_eligible": bool(not zero[origin] and not zero[origin + 1]),
        }
        if is_intraday:
            own_values = np.concatenate((own[origin - 19:origin], own_intraday[origin]))
            market_values = np.concatenate((market[origin - 19:origin], market_intraday_values[origin]))
            own_prefix, market_prefix = "own_i2d", "market_i2d"
        else:
            own_values = own[origin - 19:origin + 1]
            market_values = market[origin - 19:origin + 1]
            own_prefix, market_prefix = "own_d2d", "market_d2d"
        for index, value in enumerate(own_values):
            row[f"{own_prefix}_{index:02d}"] = float(value)
        for index, value in enumerate(market_values):
            row[f"{market_prefix}_{index:02d}"] = float(value)
        rows.append(row)
    return pl.DataFrame(rows)


def predictor_columns(frame: pl.DataFrame, scheme: str) -> list[str]:
    """Choose predictors without redefining the target or the eligibility set."""
    if scheme not in ("single", "universal", "augmented"):
        raise ValueError("scheme must be single, universal, or augmented")
    own = sorted(column for column in frame.columns if column.startswith("own_"))
    market = sorted(column for column in frame.columns if column.startswith("market_"))
    if not own or not market:
        raise ValueError("next-day feature columns are incomplete")
    return own if scheme in ("single", "universal") else own + market


def lstm_sequence_columns(
    frame: pl.DataFrame, scheme: str, drop_positions: tuple[int, ...] = ()
) -> tuple[list[str], int, int]:
    """Return time-major LSTM columns, optionally removing matched time positions.

    For Augmented models a removed position always drops both the own-stock and
    market channels. This keeps the ablation symmetric and preserves the
    sequence interpretation used by :class:`PaperLSTM`.
    """
    if scheme not in ("universal", "augmented"):
        raise ValueError("LSTM scheme must be universal or augmented")
    own = sorted(column for column in frame.columns if column.startswith("own_"))
    market = sorted(column for column in frame.columns if column.startswith("market_"))
    if not own or len(own) != len(market):
        raise ValueError("next-day LSTM channels are incomplete")
    dropped = tuple(sorted(set(drop_positions)))
    if len(dropped) != len(drop_positions):
        raise ValueError("duplicate LSTM drop positions")
    if any(position < 0 or position >= len(own) for position in dropped):
        raise ValueError("LSTM drop position is outside the sequence")
    kept = [position for position in range(len(own)) if position not in dropped]
    if not kept:
        raise ValueError("LSTM ablation cannot remove the entire sequence")
    if scheme == "universal":
        return [own[position] for position in kept], len(kept), 1
    columns = [column for position in kept for column in (own[position], market[position])]
    return columns, len(kept), 2


def har_feature_frame(frame: pl.DataFrame, scheme: str) -> tuple[pl.DataFrame, list[str]]:
    """Build author-inspired HAR predictors under the frozen next-day contract.

    Daily2Daily follows ``hf_hard.py``: current own log RV plus rolling means
    over 2, 5, 10, and 20 days; Augmented adds the corresponding market
    means.  Intraday2Daily replaces current own/market daily terms with the
    ordered current-day intraday vector and computes 2/5/10/19-day summaries
    only from the retained prior daily values.
    """
    if scheme not in ("single", "universal", "augmented"):
        raise ValueError("scheme must be single, universal, or augmented")
    own = sorted(column for column in frame.columns if column.startswith("own_"))
    market = sorted(column for column in frame.columns if column.startswith("market_"))
    if not own or len(own) != len(market):
        raise ValueError("next-day own and market feature channels are incomplete")
    expressions = []
    names = []
    if own[0].startswith("own_d2d"):
        if len(own) != 20:
            raise ValueError("Daily2Daily HAR requires 20 daily inputs")
        expressions.append(pl.col(own[-1]).alias("har_own_current")); names.append("har_own_current")
        for window in (2, 5, 10, 20):
            name = f"har_own_mean_{window}"
            expressions.append(pl.mean_horizontal(*[pl.col(column) for column in own[-window:]]).alias(name)); names.append(name)
        if scheme == "augmented":
            for window in (2, 5, 10, 20):
                name = f"har_market_mean_{window}"
                expressions.append(pl.mean_horizontal(*[pl.col(column) for column in market[-window:]]).alias(name)); names.append(name)
    elif own[0].startswith("own_i2d"):
        prior_days = 19
        if len(own) <= prior_days:
            raise ValueError("Intraday2Daily HAR lacks current-day intraday inputs")
        for slot, column in enumerate(own[prior_days:]):
            name = f"har_own_intraday_{slot:02d}"
            expressions.append(pl.col(column).alias(name)); names.append(name)
        for window in (2, 5, 10, 19):
            name = f"har_own_prior_mean_{window}"
            expressions.append(pl.mean_horizontal(*[pl.col(column) for column in own[prior_days-window:prior_days]]).alias(name)); names.append(name)
        if scheme == "augmented":
            for slot, column in enumerate(market[prior_days:]):
                name = f"har_market_intraday_{slot:02d}"
                expressions.append(pl.col(column).alias(name)); names.append(name)
            for window in (2, 5, 10, 19):
                name = f"har_market_prior_mean_{window}"
                expressions.append(pl.mean_horizontal(*[pl.col(column) for column in market[prior_days-window:prior_days]]).alias(name)); names.append(name)
    else:
        raise ValueError("unrecognized next-day feature task")
    return frame.with_columns(expressions), names
