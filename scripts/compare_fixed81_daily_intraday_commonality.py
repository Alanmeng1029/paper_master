"""Compare daily and intraday monthly commonality on common months."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from correct_fixed81_slot_commonality import add_paper_rv
from generate_fixed81_commonality import adjusted_r_squared, observation_frame, svg_line_chart, write_csv
from intraday_volatility.io import atomic_json


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def intraday_regressions(frame: pl.DataFrame, horizon: int) -> list[dict]:
    use = add_paper_rv(frame).with_columns(pl.col("trade_date").dt.strftime("%Y-%m").alias("month"))
    rows = []
    for (month, code), group in use.group_by(["month", "ts_code"]):
        value, status = adjusted_r_squared(group["rv"].to_numpy(), group["market_rv"].to_numpy())
        rows.append({"horizon_minutes": horizon, "period": month, "ts_code": code, "n": group.height,
                     "adjusted_r_squared": value, "status": status})
    return sorted(rows, key=lambda row: (row["period"], row["ts_code"]))


def aggregate_months(rows: list[dict]) -> pl.DataFrame:
    valid = pl.DataFrame(rows).filter(pl.col("status") == "estimated")
    return (valid.group_by(["horizon_minutes", "period"])
            .agg(pl.len().alias("stock_count"),
                 pl.col("adjusted_r_squared").mean().alias("stock_equal_adjusted_r_squared"),
                 pl.col("adjusted_r_squared").std().alias("std_across_stocks"))
            .sort(["horizon_minutes", "period"]))


def moving_block_mean_ci(values: np.ndarray, seed: int = 42, block_length: int = 6,
                         draws: int = 2000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) < block_length:
        raise ValueError("not enough months for moving-block bootstrap")
    rng = np.random.default_rng(seed)
    starts = np.arange(len(values) - block_length + 1)
    blocks_needed = int(np.ceil(len(values) / block_length))
    means = np.empty(draws)
    for draw in range(draws):
        chosen = rng.choice(starts, size=blocks_needed, replace=True)
        sample = np.concatenate([values[start:start + block_length] for start in chosen])[:len(values)]
        means[draw] = sample.mean()
    low, high = np.quantile(means, [.025, .975])
    return float(low), float(high)


def comparison_summary(panel: pl.DataFrame) -> list[dict]:
    frequencies = sorted(panel["frequency"].unique().to_list())
    wide = panel.pivot(on="frequency", index="period", values="stock_equal_adjusted_r_squared").drop_nulls()
    rows = []
    daily = wide["daily"].to_numpy()
    for frequency in frequencies:
        values = wide[frequency].to_numpy()
        difference = values - daily
        low, high = moving_block_mean_ci(difference)
        rows.append({"frequency": frequency, "common_months": wide.height,
                     "mean_monthly_stock_equal_adjusted_r_squared": float(values.mean()),
                     "std_over_months": float(values.std(ddof=1)),
                     "mean_difference_vs_daily": float(difference.mean()),
                     "difference_vs_daily_block_bootstrap_ci_low": low,
                     "difference_vs_daily_block_bootstrap_ci_high": high,
                     "block_length_months": 6, "bootstrap_draws": 2000, "bootstrap_seed": 42})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/research_v3_author"))
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/research_v3_author/reports_current/commonality_daily_intraday"))
    args = parser.parse_args()
    daily_path = args.root / "reports_current/daily_commonality/daily_commonality_monthly.csv"
    if not daily_path.is_file():
        raise FileNotFoundError("paper-RV daily commonality output is unavailable")
    daily = pl.read_csv(daily_path).select(
        "period", "stock_count", "stock_equal_adjusted_r_squared", "std_across_stocks").with_columns(
            pl.lit("daily").alias("frequency"))
    all_regressions = []
    monthly_frames = [daily]
    fingerprints = {str(daily_path): sha256(daily_path)}
    for horizon in (10, 30, 60):
        rows = intraday_regressions(observation_frame(args.root, horizon), horizon)
        all_regressions.extend(rows)
        monthly = aggregate_months(rows).with_columns(
            pl.col("horizon_minutes").cast(pl.String).add("m").alias("frequency")).drop("horizon_minutes")
        monthly_frames.append(monthly)
        manifest = args.root / "observations_fixed81_zero_flags" / f"horizon={horizon}" / "manifest.json"
        fingerprints[str(manifest)] = sha256(manifest)
    panel = pl.concat(monthly_frames, how="diagonal_relaxed").select(
        "frequency", "period", "stock_count", "stock_equal_adjusted_r_squared", "std_across_stocks")
    summary = comparison_summary(panel)
    write_csv(args.output / "intraday_monthly_stock_regressions.csv", all_regressions)
    write_csv(args.output / "monthly_commonality_panel.csv", panel.sort(["period", "frequency"]).to_dicts())
    write_csv(args.output / "comparison_summary.csv", summary)
    common = panel.pivot(on="frequency", index="period", values="stock_equal_adjusted_r_squared").drop_nulls().sort("period")
    series = {frequency: [(index, value) for index, value in enumerate(common[frequency].to_list())]
              for frequency in ("daily", "10m", "30m", "60m")}
    svg_line_chart(args.output / "figure_4_daily_intraday_commonality.svg",
                   "Monthly RV commonality: daily and intraday", series, "common month index",
                   "stock-equal adjusted R²")
    atomic_json({"asset": "fixed81_daily_intraday_commonality_comparison", "common_months": common.height,
                 "estimation": "Eq. (5)-(6) RV levels; per stock and month; equal stock mean",
                 "uncertainty": "six-month moving-block bootstrap of paired monthly differences; 2000 draws; seed 42",
                 "inputs": fingerprints, "script_hash": sha256(Path(__file__))}, args.output / "manifest.json")
    (args.output / "REPORT.md").write_text(
        "# Daily and intraday commonality\n\n"
        "All frequencies use Eq. (5)-(6) RV-level stock regressions and the same common calendar months. "
        "The mean compares equal-stock monthly adjusted R-squared. Stability is described by the standard "
        "deviation over months. Paired intraday-minus-daily mean differences use a six-month moving-block "
        "bootstrap with 2,000 draws and seed 42. Cross-stock dispersion remains a separate column.\n",
        encoding="utf-8")
    print(json.dumps({"output": str(args.output), "common_months": common.height, "summary": summary}))


if __name__ == "__main__":
    main()
