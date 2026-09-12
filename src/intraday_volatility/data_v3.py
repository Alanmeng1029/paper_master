"""Versioned A-share observations and author-compatible preprocessing.

Interval construction is independent of pools. Histories before index entry
are retained. No V2 artifacts are overwritten by this module.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
import shutil
import numpy as np
import polars as pl

from .author_protocol import AuthorConfig, author_transform, bins_per_day, should_clip
from .features_v2 import _pool_rows
from .io import atomic_parquet, atomic_json, file_fingerprint, write_manifest
from .research_v2 import BAR_COLUMNS, _returns, _intervals, select_liquid100


def enriched_intervals(bars: pl.DataFrame, day: date, epsilon: float) -> pl.DataFrame:
    if bars.unique(["ts_code", "minute_index"]).height != bars.height:
        raise ValueError(f"duplicate stock-minute keys on {day}; resolve source duplicates before production")
    clean = bars.filter(pl.col("close").is_finite() & (pl.col("close") > 0) & pl.col("minute_index").is_between(0, 240))
    returns = _returns(clean)
    base = _intervals(returns, day, epsilon)
    extras = []
    for horizon in (10, 30, 60):
        block = (returns.filter(pl.col("minute_index") != 0)
                 .with_columns(pl.when(pl.col("session") == "AM").then((pl.col("minute_index")-1)//horizon)
                               .otherwise((pl.col("minute_index")-121)//horizon).cast(pl.Int16).alias("time_block")))
        r = pl.col("log_return")
        extra = (block.group_by("ts_code", "session", "time_block")
                 .agg(r.sum().alias("return"), r.pow(2).filter(r > 0).sum().alias("rv_positive"),
                      r.pow(2).filter(r < 0).sum().alias("rv_negative"), r.pow(4).sum().alias("sum_r4"))
                 .with_columns(pl.lit(horizon).cast(pl.Int16).alias("horizon_minutes")))
        extras.append(extra)
    out = base.join(pl.concat(extras), on=["ts_code", "session", "time_block", "horizon_minutes"], validate="1:1")
    return out.with_columns(
        ((pl.col("n_adjacent_returns") == pl.col("horizon_minutes") -
          ((pl.col("session") == "PM") & (pl.col("time_block") == 0)).cast(pl.Int16)) &
         (pl.col("n_observed_returns") == pl.col("horizon_minutes"))).alias("structural_complete"),
        (pl.col("n_adjacent_returns") / 3 * pl.col("sum_r4")).alias("rq"))


def build_v3_reference(config: AuthorConfig) -> dict:
    dest = config.root / "reference"
    dest.mkdir(parents=True, exist_ok=True)
    inputs = []
    for name in ("membership_intervals.parquet", "instruments.parquet", "trading_calendar.parquet"):
        source = config.path("legacy_reference") / name
        inputs.append(source)
        if (dest/name).exists() and file_fingerprint([source]) != file_fingerprint([source]):
            raise ValueError("reference changed")
        shutil.copyfile(source, dest/name)
    membership = pl.read_parquet(dest / "membership_intervals.parquet")
    write_manifest(dest, asset="author_v3_reference", config={"protocol": config.values["protocol"],
                   "membership_status": "unverified_legacy_membership"}, inputs=inputs, rows=membership.height)
    return {"membership_rows": membership.height}


def build_v3_intervals(config: AuthorConfig, start: date, end: date) -> dict:
    ref = config.root / "reference"
    calendar = pl.read_parquet(ref / "trading_calendar.parquet").filter(
        pl.col("is_observed_market_day") & pl.col("trade_date").is_between(start, end)).sort("trade_date")
    codes = pl.read_parquet(ref / "membership_intervals.parquet")["ts_code"].unique()
    count = 0
    for day in calendar["trade_date"]:
        source = config.path("source_root") / "canonical/minute"
        inputs = sorted(source.glob(f"year={day:%Y}/month={day:%m}/trade_date={day}/*.parquet"))
        if not inputs:
            raise FileNotFoundError(f"raw minutes absent for observed trading date {day}")
        dest = config.root / "intervals" / f"year={day.year}" / f"trade_date={day}" / "intervals.parquet"
        identity = {"source": file_fingerprint(inputs), "code": file_fingerprint([Path(__file__), Path(__file__).with_name('research_v2.py')]),
                    "config": config.fingerprint}
        marker = dest.with_suffix(".json")
        if dest.exists() and marker.exists():
            import json
            if json.loads(marker.read_text()) != identity:
                raise ValueError(f"stale interval checkpoint: {dest}")
            continue
        bars = pl.read_parquet(inputs, columns=BAR_COLUMNS).filter(pl.col("ts_code").is_in(codes.implode()))
        result = enriched_intervals(bars, day, float(config.values["epsilon"]))
        atomic_parquet(result, dest)
        atomic_json(identity, marker)
        count += 1
        print({"date": str(day), "rows": result.height}, flush=True)
    return {"processed_days": count}


def build_v3_liquid100(config: AuthorConfig) -> dict:
    files = sorted((config.root / "intervals").glob("year=*/trade_date=*/intervals.parquet"))
    if not files:
        raise FileNotFoundError("build v3 intervals first")
    daily = (pl.scan_parquet(files).filter(pl.col("horizon_minutes") == 10)
             .group_by("trade_date", "ts_code").agg(pl.col("amount_cny").sum()).collect())
    ref = config.root / "reference"
    out = select_liquid100(daily, pl.read_parquet(ref / "trading_calendar.parquet"),
                          pl.read_parquet(ref / "membership_intervals.parquet"))
    atomic_parquet(out, ref / "liquid100_monthly.parquet")
    write_manifest(ref / "liquid100_audit", asset="liquid100_month_start_prior60", config={"config": config.fingerprint},
                   inputs=files, rows=out.height)
    return {"months": out["month"].n_unique(), "rows": out.height}


def daily_observations(intervals: pl.DataFrame) -> pl.DataFrame:
    """A full day is 239 adjacent returns, including the structural PM first bin.

    Uses one horizon only; daily RV must not change when the predictor horizon changes.
    """
    days = (intervals.group_by("ts_code", "trade_date")
            .agg(pl.col("rv_1m").sum(), pl.col("return").sum(), pl.col("rv_positive").sum(),
                 pl.col("rv_negative").sum(), pl.col("sum_r4").sum(),
                 pl.col("n_adjacent_returns").sum(), pl.col("structural_complete").all()))
    return days.with_columns((pl.col("n_adjacent_returns") == 239).alias("structural_complete"),
                             (pl.col("sum_r4") * 239/3).alias("rq"))


def prepare_observations(config: AuthorConfig, pool: str, horizon: int, model: str, *, cutoff: date | None = None) -> dict:
    """One compact file per stock; native Rust then expands lag/rolling features.

    Global clipping is deliberately labelled retrospective, as in author code.
    causal_train is a separate robustness path; cutoff is mandatory and hashed.
    """
    if config.values["preprocessing"] == "causal_train" and cutoff is None:
        raise ValueError("causal_train requires an explicit training cutoff and separate output version")
    root = config.root
    files = sorted((root / "intervals").glob("year=*/trade_date=*/intervals.parquet"))
    if not files:
        raise FileNotFoundError("v3 enriched interval files are missing")
    ref = root / "reference"
    calendar = (pl.read_parquet(ref / "trading_calendar.parquet")
                .filter(pl.col("is_observed_market_day") & pl.col("trade_date").is_between(
                    date.fromisoformat(config.values["start"]), date.fromisoformat(config.values["end"])))
                .select("trade_date").sort("trade_date"))
    members = pl.read_parquet(ref / "membership_intervals.parquet")
    read_horizon = 10 if horizon == 240 else horizon
    panel = pl.scan_parquet(files).filter(pl.col("horizon_minutes") == read_horizon).collect()
    panel = panel.join(calendar, on="trade_date")
    if panel.unique(["ts_code", "trade_date", "session", "time_block"]).height != panel.height:
        raise ValueError("duplicate interval keys")
    daily = daily_observations(panel)
    n = bins_per_day(horizon)
    if horizon == 240:
        panel = daily.with_columns(pl.lit("DAY").alias("session"), pl.lit(0).cast(pl.Int16).alias("time_block"),
                                   pl.lit(240).alias("horizon_minutes"))
    if pool == "liquid100":
        monthly = pl.read_parquet(ref / "liquid100_monthly.parquet").select("month", "ts_code")
        membership_grid = (calendar.join(panel.select("ts_code").unique(), how="cross")
                           .with_columns(pl.col("trade_date").dt.truncate("1mo").alias("month"))
                           .join(monthly, on=["month", "ts_code"]).select("trade_date", "ts_code").unique())
    else:
        membership_grid = _pool_rows(panel, members, pool).select("trade_date", "ts_code").unique()
        # Use calendar/reference eligibility, even when the member has no bars that day.
        selected = members if pool == "union" else members.filter(pl.col("index_code") == {"csi300": "000300.SH", "csi500": "000905.SH"}[pool])
        membership_grid = (calendar.join(selected, how="cross")
                           .filter((pl.col("effective_from") <= pl.col("trade_date")) &
                                   (pl.col("effective_to").is_null() | (pl.col("trade_date") < pl.col("effective_to"))))
                           .select("trade_date", "ts_code").unique())
    slots = pl.DataFrame({"slot": range(n), "session": ["DAY"] if n == 1 else ["AM"]*(n//2)+["PM"]*(n//2),
                         "time_block": [0] if n == 1 else list(range(n//2))*2}).with_columns(pl.col("time_block").cast(pl.Int16))
    grid = calendar.join(slots, how="cross").sort("trade_date", "slot")
    output = root / "prepared" / f"pool={pool}" / f"horizon={horizon}" / f"model={model}"
    output.mkdir(parents=True, exist_ok=True)
    identity = {"config": config.fingerprint, "model": model, "pool": pool, "horizon": horizon, "cutoff": str(cutoff),
                "input": file_fingerprint(files + list(ref.glob("*.parquet"))), "code": file_fingerprint([Path(__file__), Path(__file__).with_name('author_protocol.py')])}
    marker = output / "manifest.json"
    if marker.exists():
        import json
        previous = json.loads(marker.read_text())
        if previous["identity"] != identity:
            raise ValueError("prepared identity changed; choose a fresh output root")
        return {"stocks": previous["stocks"], "status": "already_complete"}
    market_sum = np.zeros(grid.height)
    market_n = np.zeros(grid.height, dtype=int)
    expected_by_day = membership_grid.group_by("trade_date").len().rename({"len": "expected_member_n"})
    expected = grid.join(expected_by_day, on="trade_date", how="left")["expected_member_n"].fill_null(0).to_numpy()
    outputs = []
    for (code,), group in panel.partition_by("ts_code", as_dict=True).items():
        # Histories for this stock include dates before pool entry.
        obs = grid.join(group.drop("ts_code"), on=["trade_date", "session", "time_block"], how="left", validate="1:1")
        if obs.height != grid.height:
            raise ValueError("invalid calendar grid")
        eligible = (grid.join(membership_grid.filter(pl.col("ts_code") == code).select("trade_date").with_columns(pl.lit(True).alias("member")),
                              on="trade_date", how="left")["member"].fill_null(False).to_numpy())
        structural = obs["structural_complete"].fill_null(False).to_numpy()
        raw = np.where(structural, obs["rv_1m"].to_numpy(), np.nan)
        fit = None if cutoff is None else obs["trade_date"].to_numpy() < np.datetime64(cutoff)
        transformed, bounds = author_transform(raw, clip=should_clip(model, horizon), quantiles=config.values["quantiles"], fit_mask=fit)
        ret, ret_bounds = author_transform(np.where(structural, obs["return"].to_numpy(), np.nan),
                                          clip=should_clip(model, horizon), quantiles=config.values["quantiles"], fit_mask=fit)
        log = np.log(transformed + float(config.values["epsilon"]))
        valid = np.isfinite(log) & eligible
        market_sum += np.where(valid, log, 0)
        market_n += valid
        own_daily = daily.filter(pl.col("ts_code") == code).select(
            "trade_date", *[pl.when(pl.col("structural_complete")).then(pl.col(c)).otherwise(None).alias("day_"+c)
                            for c in ("rv_1m", "rv_positive", "rv_negative", "rq")])
        day_columns = grid.join(own_daily, on="trade_date", how="left")
        data = grid.with_columns(pl.lit(code).alias("ts_code"), pl.Series("log_rv", log),
                                pl.Series("raw_log_rv", np.log(raw + float(config.values["epsilon"]))),
                                pl.Series("return", ret), pl.Series("is_member", eligible), pl.Series("is_observed", structural))
        for c in ("rv_positive", "rv_negative", "rq"):
            data = data.with_columns(pl.Series(c, obs[c].to_numpy()))
        for c in ("day_rv_1m", "day_rv_positive", "day_rv_negative", "day_rq"):
            data = data.with_columns(day_columns[c])
        dest = output / f"stock={code}" / "observations.parquet"
        atomic_parquet(data, dest)
        atomic_json({"vol_bounds": bounds, "return_bounds": ret_bounds, "missing_before_fill": int((~structural).sum()),
                     "preprocessing": config.values["preprocessing"], "retrospective": cutoff is None,
                     "return_definition": "sum of adjacent within-session minute log returns; author CSV units unavailable"}, dest.with_suffix("json"))
        outputs.append(dest)
    inclusive = np.divide(market_sum, market_n, out=np.full(grid.height, np.nan), where=market_n>0)
    coverage = np.divide(market_n, expected, out=np.zeros(grid.height), where=expected>0)
    for dest in outputs:
        data = pl.read_parquet(dest)
        own = data["log_rv"].to_numpy()
        included = data["is_member"].to_numpy() & np.isfinite(own)
        loo = np.divide(market_sum-np.where(included, own, 0), market_n-included,
                        out=np.full(grid.height, np.nan), where=(market_n-included)>0)
        market = inclusive if config.values["market"] == "inclusive_mean_log" else loo
        data = data.with_columns(pl.Series("market_log_rv", market), pl.Series("market_inclusive", inclusive),
                                 pl.Series("market_loo", loo), pl.Series("market_n", market_n),
                                 pl.Series("market_coverage", coverage))
        atomic_parquet(data, dest)
    atomic_json({"identity": identity, "stocks": len(outputs), "grid_rows": grid.height,
                 "retrospective": config.values["preprocessing"] == "author_global"}, marker)
    return {"stocks": len(outputs), "grid_rows_per_stock": grid.height}
