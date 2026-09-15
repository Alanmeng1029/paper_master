"""Paper-supplement SHAR and HARQ features for fixed81 next-day forecasts."""
from __future__ import annotations

import numpy as np
import polars as pl

from .author_protocol import author_transform
from .fixed81_nextday import har_feature_frame


def transform_component(values: np.ndarray, *, epsilon: float, quantiles: list[float], log: bool) -> np.ndarray:
    """Apply the frozen author-style ffill and full-sample clipping contract."""
    transformed, _ = author_transform(np.asarray(values, dtype=float), clip=True, quantiles=quantiles)
    if not np.isfinite(transformed).all() or (transformed < 0).any():
        raise ValueError("robustness component transform produced invalid values")
    return np.log(transformed + epsilon) if log else transformed


def align_intraday_components(
    observations: pl.DataFrame,
    raw_intervals: pl.DataFrame,
    *,
    horizon: int,
    epsilon: float,
    quantiles: list[float],
) -> pl.DataFrame:
    """Align raw semi-RV/RQ to the exact transformed observation grid."""
    keys = ["trade_date", "session", "time_block"]
    required_observation = set(keys + ["slot", "log_rv"])
    required_raw = set(keys + ["horizon_minutes", "rv_positive", "rv_negative", "rq", "structural_complete"])
    if missing := required_observation.difference(observations.columns):
        raise ValueError(f"intraday observations missing columns: {sorted(missing)}")
    if missing := required_raw.difference(raw_intervals.columns):
        raise ValueError(f"raw intervals missing columns: {sorted(missing)}")
    grid = observations.select(keys + ["slot", "log_rv"]).sort(["trade_date", "slot"])
    raw = (raw_intervals.filter(pl.col("horizon_minutes") == horizon)
           .select(keys + ["rv_positive", "rv_negative", "rq", "structural_complete"])
           .sort(keys))
    if raw.unique(keys).height != raw.height:
        raise ValueError("duplicate raw intraday component keys")
    aligned = grid.join(raw, on=keys, how="left", validate="1:1")
    structural = aligned["structural_complete"].fill_null(False).to_numpy()
    output = aligned.select("trade_date", "slot", "log_rv")
    for column, log in (("rv_positive", True), ("rv_negative", True), ("rq", False)):
        values = np.where(structural, aligned[column].to_numpy(), np.nan)
        values = transform_component(values, epsilon=epsilon, quantiles=quantiles, log=log)
        output = output.with_columns(pl.Series(f"robust_{column}", values))
    return output


def robust_feature_frame(
    base: pl.DataFrame,
    daily: pl.DataFrame,
    *,
    model: str,
    scheme: str,
    epsilon: float,
    quantiles: list[float],
    intraday_components: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, list[str]]:
    """Construct Eq. (26)/(28) predictors on the canonical next-day rows.

    The paper defines RV after a log transform. Semi-RVs are therefore logged
    after the same ffill/clip policy. RQ remains in levels in the HARQ
    interaction ``log(RV) * sqrt(RQ)``. Augmented adds the already-audited
    market HAR channel; the paper does not define market semi-RV or market RQ.
    """
    if model not in ("shar", "harq"):
        raise ValueError("model must be shar or harq")
    if scheme not in ("single", "universal", "augmented"):
        raise ValueError("invalid training scheme")
    required_daily = {"trade_date", "daily_log_rv", "rv_positive", "rv_negative", "rq"}
    if missing := required_daily.difference(daily.columns):
        raise ValueError(f"daily robustness data missing columns: {sorted(missing)}")
    ordered_daily = daily.sort("trade_date")
    daily_dates = ordered_daily["trade_date"].to_numpy()
    origin_dates = base.sort("trade_date")["trade_date"].to_numpy()
    indices = np.searchsorted(daily_dates, origin_dates)
    if (indices >= len(daily_dates)).any() or not np.array_equal(daily_dates[indices], origin_dates):
        raise ValueError("robust daily components do not cover next-day origins")
    positive = transform_component(ordered_daily["rv_positive"].to_numpy(), epsilon=epsilon,
                                   quantiles=quantiles, log=True)
    negative = transform_component(ordered_daily["rv_negative"].to_numpy(), epsilon=epsilon,
                                   quantiles=quantiles, log=True)
    rq = transform_component(ordered_daily["rq"].to_numpy(), epsilon=epsilon,
                             quantiles=quantiles, log=False)
    out = base.sort("trade_date")
    own = sorted(column for column in out.columns if column.startswith("own_"))
    expressions: list[pl.Expr] = []
    names: list[str] = []

    if own and own[0].startswith("own_d2d"):
        if len(own) != 20 or intraday_components is not None:
            raise ValueError("traditional SHAR/HARQ requires exactly 20 daily inputs")
        if model == "shar":
            out = out.with_columns(
                pl.Series("shar_own_positive_current", positive[indices]),
                pl.Series("shar_own_negative_current", negative[indices]),
            )
            names.extend(["shar_own_positive_current", "shar_own_negative_current"])
        else:
            out = out.with_columns(
                pl.col(own[-1]).alias("harq_own_current"),
                (pl.col(own[-1]) * pl.Series("sqrt_rq", np.sqrt(rq[indices]))).alias("harq_own_rq_interaction"),
            )
            names.extend(["harq_own_current", "harq_own_rq_interaction"])
        for window in (5, 20):
            name = f"{model}_own_mean_{window}"
            expressions.append(pl.mean_horizontal(*[pl.col(column) for column in own[-window:]]).alias(name))
            names.append(name)
    elif own and own[0].startswith("own_i2d"):
        if intraday_components is None:
            raise ValueError("Intraday2Daily SHAR/HARQ requires aligned intraday components")
        prior_days = 19
        bins = len(own) - prior_days
        component = intraday_components.sort(["trade_date", "slot"])
        expected_dates = np.repeat(origin_dates, bins)
        selected = component.filter(pl.col("trade_date").is_in(pl.Series(origin_dates)))
        if (selected.height != len(expected_dates)
                or not np.array_equal(selected["trade_date"].to_numpy(), expected_dates)
                or not np.array_equal(selected["slot"].to_numpy(), np.tile(np.arange(bins), len(origin_dates)))):
            raise ValueError("intraday robust component origin grid differs from canonical rows")
        if model == "shar":
            pos = selected["robust_rv_positive"].to_numpy().reshape(len(origin_dates), bins)
            neg = selected["robust_rv_negative"].to_numpy().reshape(len(origin_dates), bins)
            for slot in range(bins):
                for sign, values in (("positive", pos), ("negative", neg)):
                    name = f"shar_own_{sign}_{slot:02d}"
                    out = out.with_columns(pl.Series(name, values[:, slot])); names.append(name)
        else:
            rq_matrix = selected["robust_rq"].to_numpy().reshape(len(origin_dates), bins)
            for slot, column in enumerate(own[prior_days:]):
                current = f"harq_own_intraday_{slot:02d}"
                interaction = f"harq_own_rq_interaction_{slot:02d}"
                out = out.with_columns(
                    pl.col(column).alias(current),
                    (pl.col(column) * pl.Series("sqrt_rq", np.sqrt(rq_matrix[:, slot]))).alias(interaction),
                )
                names.extend([current, interaction])
        for window in (5, 19):
            name = f"{model}_own_prior_mean_{window}"
            expressions.append(pl.mean_horizontal(*[pl.col(column) for column in own[prior_days-window:prior_days]]).alias(name))
            names.append(name)
    else:
        raise ValueError("unrecognized canonical next-day task")
    if expressions:
        out = out.with_columns(expressions)
    if scheme == "augmented":
        out, har_names = har_feature_frame(out, "augmented")
        market_names = [name for name in har_names if name.startswith("har_market_")]
        if not market_names:
            raise ValueError("augmented robustness model lacks market features")
        names.extend(market_names)
    if not out.select(names).to_numpy().dtype.kind in "fc" or not np.isfinite(out.select(names).to_numpy()).all():
        raise ValueError("nonfinite robustness predictors")
    return out, names
