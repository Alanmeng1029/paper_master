"""Build first-window causal 30-minute observation panel for historical stock pool."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from intraday_volatility.author_protocol import author_transform
from intraday_volatility.fixed81_contract import fitting_windows


def main() -> None:
    root = Path("artifacts/research_v3_author")
    project = root / "reports_current/pretest_universe_2022"
    out = project / "observations/horizon=30"
    out.mkdir(parents=True, exist_ok=True)
    members = pl.read_csv(project / "selected_members.csv").sort("ts_code")
    codes = members["ts_code"].to_list()
    if len(codes) != 88 or len(set(codes)) != 88:
        raise ValueError("historical selected stock inventory changed")
    base = root / "causal_clip_pilot_30m/observations/horizon=30"
    baseline_codes = set(pl.read_parquet(root / "reference/fixed_universe/members.parquet")["ts_code"].to_list())
    example = pl.read_parquet(base / "stock=000001.SZ/observations.parquet").sort("trade_date", "slot")
    grid = example.select("trade_date", "slot", "session", "time_block")
    calendar = grid["trade_date"].unique(maintain_order=True).to_list()
    start, end, finish = next(fitting_windows(len(calendar), 1000, 250))
    first_test = calendar[end]
    if str(first_test) != "2022-03-17":
        raise ValueError("pilot first test date changed")
    fit_mask = np.array([(calendar[start] <= d < first_test) for d in grid["trade_date"]], dtype=bool)
    sums = np.zeros(grid.height)
    bounds = []
    for code in codes:
        paths = sorted((root / "intervals_by_stock" / f"ts_code={code}").glob("*.parquet"))
        if not paths:
            raise FileNotFoundError(f"interval shards missing for {code}")
        raw = (pl.scan_parquet(paths, hive_partitioning=False)
               .filter(pl.col("horizon_minutes") == 30)
               .select("trade_date", "session", "time_block", "rv_1m", "return", "structural_complete")
               .collect(engine="streaming"))
        if raw.unique(["trade_date", "session", "time_block"]).height != raw.height:
            raise ValueError(f"duplicate raw interval keys for {code}")
        joined = grid.join(raw, on=["trade_date", "session", "time_block"], how="left", validate="1:1")
        is_observed = joined["structural_complete"].fill_null(False).to_numpy()
        rv = joined["rv_1m"].to_numpy().copy()
        ret = joined["return"].to_numpy().copy()
        rv[~is_observed] = np.nan
        ret[~is_observed] = np.nan
        rv_ffilled, _ = author_transform(rv, clip=False)
        rv_clipped, rv_bounds = author_transform(rv, clip=True, fit_mask=fit_mask)
        ret_clipped, ret_bounds = author_transform(ret, clip=True, fit_mask=fit_mask)
        if not (np.isfinite(rv_clipped).all() and np.isfinite(ret_clipped).all()):
            raise ValueError(f"historical pool observation has leading missing values for {code}")
        if rv_bounds is None or ret_bounds is None:
            raise ValueError(f"training window clipping bounds unavailable for {code}")
        own = np.log(rv_clipped + 1e-16)
        sums += own
        data = grid.with_columns(
            pl.lit(code).alias("ts_code"), pl.Series("log_rv", own),
            pl.Series("return", ret_clipped), pl.lit(True).alias("is_member"),
            pl.Series("is_observed", is_observed),
            pl.Series("rv_zero_before_clip", rv_ffilled == 0))
        if code in baseline_codes:
            old = pl.read_parquet(base / f"stock={code}/observations.parquet").sort("trade_date", "slot")
            for column in ["log_rv", "is_observed", "rv_zero_before_clip"]:
                if not data[column].equals(old[column]):
                    raise ValueError(f"overlap member causal observation differs for {code}, {column}")
        dest = out / f"stock={code}" / "observations.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        data.write_parquet(dest, compression="zstd")
        bounds.append({"ts_code": code, "lower_rv": rv_bounds[0], "upper_rv": rv_bounds[1],
                       "raw_shards": len(paths), "observed_slots": int(is_observed.sum())})
    grid.with_columns(pl.Series("market_log_rv", sums / len(codes))) \
        .write_parquet(out / "market_observations.parquet", compression="zstd")
    pl.DataFrame(bounds).write_csv(project / "selected_clipping_bounds.csv")
    manifest = {"asset": "pretest_one_time_pool_observations", "stocks": len(codes),
                "selected_members_sha256": hashlib.sha256((project / "selected_members.csv").read_bytes()).hexdigest(),
                "first_test": str(first_test), "train_start": str(calendar[start]),
                "fit_days": end - start, "test_days": finish - end,
                "rows_per_stock": grid.height, "market": "equal_mean_of_88_causal_log_rv",
                "zero_flag": "ffilled_raw_rv_equals_zero_before_clip"}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"observation_root": str(out), "stocks": len(codes), "first_test": str(first_test)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
