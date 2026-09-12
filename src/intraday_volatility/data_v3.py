"""Versioned A-share observations and author-compatible preprocessing.

Interval construction is independent of pools. Histories before index entry
are retained. No V2 artifacts are overwritten by this module.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
import shutil
import subprocess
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
        target = dest / name
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError(f"legacy reference differs from the existing v3 copy: {name}")
        if not target.exists():
            shutil.copyfile(source, target)
    membership = pl.read_parquet(dest / "membership_intervals.parquet")
    write_manifest(dest, asset="author_v3_reference", config={"protocol": config.values["protocol"],
                   "membership_status": "unverified_legacy_membership"}, inputs=inputs, rows=membership.height)
    return {"membership_rows": membership.height}


def build_v3_intervals(config: AuthorConfig, start: date, end: date) -> dict:
    """Migrate the validated V2 interval layer and add author-v3 statistics.

    ``rv_1m`` and the clock keys are copied from the verified base layer rather
    than silently recomputed.  Raw minute bars are read only to add returns,
    semi-variances and realised quarticity; the equality check is the migration
    acceptance gate.
    """
    ref = config.root / "reference"
    calendar = pl.read_parquet(ref / "trading_calendar.parquet").filter(
        pl.col("is_observed_market_day") & pl.col("trade_date").is_between(start, end)).sort("trade_date")
    codes = pl.read_parquet(ref / "membership_intervals.parquet")["ts_code"].unique().to_list()
    count = 0
    for day in calendar["trade_date"]:
        source_root = config.path("source_root") / "canonical/minute"
        inputs = sorted(source_root.glob(f"year={day:%Y}/month={day:%m}/trade_date={day}/*.parquet"))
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
        legacy = config.path("legacy_reference").parent / "intervals" / f"year={day.year}" / f"trade_date={day}" / "intervals.parquet"
        if not legacy.exists():
            raise FileNotFoundError(f"validated V2 interval partition is absent: {legacy}")
        bars = pl.read_parquet(inputs, columns=BAR_COLUMNS).filter(pl.col("ts_code").is_in(codes))
        recomputed = enriched_intervals(bars, day, float(config.values["epsilon"]))
        keys = ["trade_date", "ts_code", "session", "time_block", "horizon_minutes"]
        base = pl.read_parquet(legacy).sort(keys)
        check = (base.select(keys + ["rv_1m", "n_adjacent_returns"])
                 .join(recomputed.select(keys + ["rv_1m", "n_adjacent_returns"]), on=keys, how="full", coalesce=True,
                       suffix="_recomputed"))
        if check.height != base.height or check["rv_1m_recomputed"].null_count() or check["rv_1m"].null_count() or not np.allclose(
                check["rv_1m"].to_numpy(), check["rv_1m_recomputed"].to_numpy(), rtol=1e-12, atol=1e-18):
            raise ValueError(f"V2 interval migration parity failed for {day}")
        extras = recomputed.drop(["rv_1m", "n_adjacent_returns", "n_observed_returns", "is_complete", "log_rv", "is_at_floor",
                                  "first_minute_index", "last_minute_index", "amount_cny", "volume_share", "origin_minute_index", "target_end_minute_index"])
        result = base.join(extras, on=keys, how="left", validate="1:1")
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


def build_v3_fixed_universe(config: AuthorConfig) -> dict:
    """Freeze the user-approved global-liquidity A-share baseline universe.

    The ranking uses full-history daily turnover, intentionally matching the
    fixed-universe / survivorship character of the paper baseline.  Candidates
    must span the first and last study dates; internal gaps up to the configured
    threshold are retained because the author preprocessing forward-fills them.
    """
    specification = config.values.get("fixed_universe")
    if not specification:
        raise ValueError("configs/author_v3.yaml needs fixed_universe settings")
    files = sorted((config.root / "intervals").glob("year=*/trade_date=*/intervals.parquet"))
    if not files:
        raise FileNotFoundError("build v3 intervals before selecting the fixed universe")
    calendar = (pl.read_parquet(config.root / "reference" / "trading_calendar.parquet")
                .filter(pl.col("is_observed_market_day")).sort("trade_date").select("trade_date"))
    days = calendar["trade_date"].to_list()
    if not days:
        raise ValueError("observed trading calendar is empty")
    horizon = int(specification["liquidity_horizon_minutes"])
    candidate_count = int(specification["candidate_count"])
    max_gap_allowed = int(specification["max_internal_missing_days"])
    daily = (pl.scan_parquet(files).filter(pl.col("horizon_minutes") == horizon)
             .group_by(["trade_date", "ts_code"]).agg(pl.col("amount_cny").sum().alias("daily_amount_cny"))
             .collect())
    ranking = (daily.group_by("ts_code").agg(
        pl.col("daily_amount_cny").sum().alias("total_amount_cny"),
        pl.len().alias("observed_days"),
        pl.col("trade_date").min().alias("first_observed_date"),
        pl.col("trade_date").max().alias("last_observed_date"))
        .with_columns((pl.col("total_amount_cny") / len(days)).alias("mean_amount_per_calendar_day"))
        .sort(["mean_amount_per_calendar_day", "ts_code"], descending=[True, False])
        .with_row_index("global_liquidity_rank", offset=1))
    candidates = ranking.head(candidate_count)
    candidate_codes = candidates["ts_code"].to_list()
    observed = {code: set(values) for code, values in
                daily.filter(pl.col("ts_code").is_in(pl.Series(candidate_codes)))
                .group_by("ts_code").agg(pl.col("trade_date")).iter_rows()}
    audits = []
    for code in candidate_codes:
        missing = [day not in observed[code] for day in days]
        first_present = next((index for index, absent in enumerate(missing) if not absent), len(days))
        last_present_reverse = next((index for index, absent in enumerate(reversed(missing)) if not absent), len(days))
        runs: list[tuple[int, int]] = []
        run_start: int | None = None
        for index, absent in enumerate([*missing, False]):
            if absent and run_start is None:
                run_start = index
            elif not absent and run_start is not None:
                runs.append((run_start, index - 1))
                run_start = None
        internal = [(start, end) for start, end in runs if start > 0 and end < len(days) - 1]
        internal_days = sum(end - start + 1 for start, end in internal)
        max_internal_gap = max((end - start + 1 for start, end in internal), default=0)
        if first_present or last_present_reverse:
            status = "excluded_endpoint_coverage"
        elif max_internal_gap > max_gap_allowed:
            status = "excluded_long_internal_gap"
        else:
            status = "accepted"
        audits.append({
            "ts_code": code,
            "missing_before_start_days": first_present,
            "missing_after_end_days": last_present_reverse,
            "internal_missing_days": internal_days,
            "internal_gap_count": len(internal),
            "max_internal_missing_days": max_internal_gap,
            "selection_status": status,
        })
    audit = candidates.join(pl.DataFrame(audits), on="ts_code", validate="1:1")
    accepted = audit.filter(pl.col("selection_status") == "accepted").sort("global_liquidity_rank")
    expected = int(specification["expected_member_count"])
    if accepted.height != expected:
        raise ValueError(f"fixed universe count changed: expected {expected}, got {accepted.height}")
    root = config.root / "reference" / "fixed_universe"
    identity = {"config": config.fingerprint, "id": specification["id"], "ranking": "full_history_total_amount / observed_calendar_days",
                "candidate_count": candidate_count, "max_internal_missing_days": max_gap_allowed,
                "first_trade_date": str(days[0]), "last_trade_date": str(days[-1])}
    marker = root / "manifest.json"
    if marker.exists():
        import json
        prior = json.loads(marker.read_text())
        if prior.get("config") != identity:
            raise ValueError("fixed universe identity changed; choose a new artifact root")
        members = root / "members.parquet"
        if members.exists():
            return {"status": "already_complete", "members": pl.read_parquet(members).height, "id": specification["id"]}
    atomic_parquet(audit, root / "global_top100_audit.parquet")
    atomic_parquet(accepted.with_columns(pl.lit(specification["id"]).alias("universe_id")), root / "members.parquet")
    atomic_parquet(audit.filter(pl.col("selection_status") != "accepted"), root / "exclusions.parquet")
    write_manifest(root, asset="author_v3_fixed_global_liquidity_universe", config=identity, inputs=files,
                   rows=accepted.height, first_date=str(days[0]), last_date=str(days[-1]),
                   extra={"candidate_rows": candidate_count, "excluded_rows": candidate_count - accepted.height,
                          "members_file": "members.parquet", "audit_file": "global_top100_audit.parquet"})
    return {"id": specification["id"], "members": accepted.height, "candidates": candidate_count,
            "endpoint_exclusions": audit.filter(pl.col("selection_status") == "excluded_endpoint_coverage").height,
            "long_gap_exclusions": audit.filter(pl.col("selection_status") == "excluded_long_internal_gap").height}


def build_v3_stock_shards(config: AuthorConfig) -> dict:
    """Repartition interval data once so feature production stays below 8 GiB.

    DuckDB executes the scan out of core and each output partition is a single
    stock's complete history.  It is a v3 structural asset, not a second
    research result; the manifest binds it to the date-partition input.
    """
    files = sorted((config.root / "intervals").glob("year=*/trade_date=*/intervals.parquet"))
    if not files:
        raise FileNotFoundError("build v3 intervals first")
    root = config.root / "intervals_by_stock"
    marker = root / "manifest.json"
    identity = {"input": file_fingerprint(files), "config": config.fingerprint, "columns": "all_v3_interval_columns"}
    if marker.exists():
        import json
        previous = json.loads(marker.read_text())
        if previous["identity"] != identity:
            raise ValueError("stock shards are stale; choose a fresh v3 artifact root")
        return {"status": "already_complete", "stocks": previous["stocks"]}
    quoted = ", ".join("'" + str(p).replace("'", "''") + "'" for p in files)
    import duckdb
    db = duckdb.connect()
    try:
        db.execute(f"SET threads TO {int(config.values['runtime']['threads'])}")
        db.execute(f"SET memory_limit TO '{int(config.values['runtime']['max_memory_gib']) - 1}GB'")
        target = str(root).replace("'", "''")
        db.execute(f"COPY (SELECT * FROM read_parquet([{quoted}], hive_partitioning=false)) TO '{target}' (FORMAT PARQUET, COMPRESSION ZSTD, PARTITION_BY (ts_code))")
    finally:
        db.close()
    stocks = len(list(root.glob("ts_code=*")))
    atomic_json({"identity": identity, "stocks": stocks}, marker)
    return {"stocks": stocks}


def build_v3_fixed_observations(config: AuthorConfig, horizon: int, model: str) -> dict:
    """Run the formal Rust-owned canonical observation producer for fixed81.

    The producer is intentionally all-or-nothing: an incomplete output root
    cannot be silently resumed or overwritten.  A manifest is written only
    after the exact member inventory and canonical grids have been validated.
    """
    if horizon not in (10, 30, 60):
        raise ValueError("fixed intraday observations require horizon 10, 30, or 60")
    specification = config.values["fixed_universe"]
    fixed_root = config.root / "reference" / "fixed_universe"
    members_file = fixed_root / "members.parquet"
    if not members_file.exists():
        raise FileNotFoundError("freeze the fixed universe before observations")
    members = pl.read_parquet(members_file).sort("ts_code")["ts_code"].to_list()
    if len(members) != int(specification["expected_member_count"]) or len(set(members)) != len(members):
        raise ValueError("fixed-universe member file violates the configured exact inventory")
    shards = [config.root / "intervals_by_stock" / f"ts_code={code}" for code in members]
    absent = [path for path in shards if not path.is_dir()]
    if absent:
        raise FileNotFoundError(f"fixed-universe stock shard absent: {absent[0]}")
    output = config.root / config.values.get("fixed_observation_directory", "observations_fixed81") / f"horizon={horizon}"
    manifest = output / "manifest.json"
    identity = {
        "protocol": config.values["protocol"],
        "fixed_universe_id": specification["id"],
        "horizon_minutes": horizon,
        "preprocessing": "author_global_ffill_then_full_sample_clip_then_log",
        "market": "inclusive_equal_weight_fixed_universe_separate_file",
        "target_policy": config.values["target_policy"],
        "zero_flag": "author_ffill_rv_equals_zero_before_clip_v1",
    }
    if manifest.exists():
        import json
        previous = json.loads(manifest.read_text())
        if previous.get("config") != identity:
            raise ValueError("fixed observation identity changed; choose a new output root")
        return {"status": "already_complete", "root": str(output), "stocks": len(members), "horizon": horizon}
    if output.exists():
        raise ValueError(f"incomplete fixed observation root exists and is intentionally not reused: {output}")
    binary = config.project / "rust" / "target" / "release" / "intraday-vol-observations-v3-rust"
    if not binary.is_file():
        raise FileNotFoundError(f"release Rust producer is missing: {binary}; build it before formal production")
    subprocess.run([
        str(binary), "--artifact-root", str(config.root), "--output-root", str(output),
        "--pool", "fixed", "--fixed-universe", str(members_file), "--horizon", str(horizon), "--model", model,
    ], check=True)
    observations = sorted(output.glob("stock=*/observations.parquet"))
    observed_codes = sorted(path.parent.name.removeprefix("stock=") for path in observations)
    if observed_codes != members:
        raise ValueError("Rust fixed observation stock inventory differs from members.parquet")
    bins = {10: 24, 30: 8, 60: 4}[horizon]
    calendar = (pl.read_parquet(config.root / "reference" / "trading_calendar.parquet")
                .filter(pl.col("is_observed_market_day")).sort("trade_date"))
    expected_rows = calendar.height * bins
    market = pl.read_parquet(output / "market_observations.parquet")
    if market.height != expected_rows or market.null_count().sum_horizontal().item() != 0:
        raise ValueError("fixed market observation grid is incomplete")
    for path in observations:
        frame = pl.read_parquet(path, columns=["trade_date", "slot", "ts_code", "is_member", "rv_zero_before_clip"])
        if frame["rv_zero_before_clip"].dtype != pl.Boolean or frame["rv_zero_before_clip"].null_count():
            raise ValueError(f"invalid zero flags: {path}")
        if frame.height != expected_rows or frame["ts_code"].n_unique() != 1 or not frame["is_member"].all():
            raise ValueError(f"fixed stock observation contract failed: {path}")
        expected_slots = np.tile(np.arange(bins, dtype=np.int64), calendar.height)
        if not np.array_equal(frame["slot"].to_numpy(), expected_slots):
            raise ValueError(f"fixed stock observation slot grid failed: {path}")
    inputs = [members_file, config.root / "reference" / "trading_calendar.parquet", binary]
    shard_files = [file for shard in shards for file in sorted(shard.glob("*.parquet"))]
    write_manifest(output, asset="author_v3_fixed81_observations", config=identity,
                   inputs=inputs + shard_files, rows=expected_rows * len(members),
                   first_date=str(calendar["trade_date"][0]), last_date=str(calendar["trade_date"][-1]),
                   extra={"stocks": len(members), "rows_per_stock": expected_rows,
                          "market_rows": expected_rows, "market_file": "market_observations.parquet",
                          "member_file": str(members_file.relative_to(config.root))})
    return {"root": str(output), "stocks": len(members), "rows_per_stock": expected_rows,
            "market_rows": expected_rows, "horizon": horizon}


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
    shard_root = root / "intervals_by_stock"
    stock_dirs = sorted(shard_root.glob("ts_code=*"))
    if not stock_dirs:
        raise FileNotFoundError("build author-v3 stock shards first; whole-panel collection exceeds the 8 GiB budget")
    ref = root / "reference"
    calendar = (pl.read_parquet(ref / "trading_calendar.parquet")
                .filter(pl.col("is_observed_market_day") & pl.col("trade_date").is_between(
                    date.fromisoformat(config.values["start"]), date.fromisoformat(config.values["end"])))
                .select("trade_date").sort("trade_date"))
    members = pl.read_parquet(ref / "membership_intervals.parquet")
    read_horizon = 10 if horizon == 240 else horizon
    n = bins_per_day(horizon)
    if horizon == 240:
        panel = daily.with_columns(pl.lit("DAY").alias("session"), pl.lit(0).cast(pl.Int16).alias("time_block"),
                                   pl.lit(240).alias("horizon_minutes"))
    if pool == "liquid100":
        monthly = pl.read_parquet(ref / "liquid100_monthly.parquet").select("month", "ts_code")
        available = pl.DataFrame({"ts_code": [x.name.removeprefix("ts_code=") for x in stock_dirs]})
        membership_grid = (calendar.join(available, how="cross")
                           .with_columns(pl.col("trade_date").dt.truncate("1mo").alias("month"))
                           .join(monthly, on=["month", "ts_code"]).select("trade_date", "ts_code").unique())
    else:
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
                "input": file_fingerprint(list(shard_root.rglob("*.parquet")) + list(ref.glob("*.parquet"))), "code": file_fingerprint([Path(__file__), Path(__file__).with_name('author_protocol.py')])}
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
    for stock_dir in stock_dirs:
        code = stock_dir.name.removeprefix("ts_code=")
        source_files = sorted(stock_dir.glob("*.parquet"))
        if not source_files:
            continue
        group = pl.read_parquet(source_files).filter(pl.col("horizon_minutes") == read_horizon)
        if "ts_code" not in group.columns:
            group = group.with_columns(pl.lit(code).alias("ts_code"))
        if group.unique(["trade_date", "session", "time_block"]).height != group.height:
            raise ValueError(f"duplicate interval keys for {code}")
        daily = daily_observations(group)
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
        own_daily = daily.select(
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
                     "return_definition": "sum of adjacent within-session minute log returns; author CSV units unavailable"}, dest.with_suffix(".json"))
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
