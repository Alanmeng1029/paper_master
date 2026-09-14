"""Daily fixed81 commonality in RV levels following paper Eq. (5)-(6)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from generate_fixed81_commonality import adjusted_r_squared, svg_line_chart, write_csv
from intraday_volatility.io import atomic_json


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paper_daily_frame(frames: list[pl.DataFrame]) -> pl.DataFrame:
    stacked = pl.concat(frames).sort(["trade_date", "ts_code"])
    required = {"trade_date", "ts_code", "daily_rv"}
    if not required.issubset(stacked.columns):
        raise ValueError(f"daily observations lack {sorted(required.difference(stacked.columns))}")
    counts = stacked.group_by("trade_date").len()
    expected = stacked["ts_code"].n_unique()
    if stacked.unique(["trade_date", "ts_code"]).height != stacked.height or not counts["len"].eq(expected).all():
        raise ValueError("daily fixed-pool grid is incomplete")
    return stacked.with_columns(
        pl.col("daily_rv").mean().over("trade_date").alias("market_daily_rv"),
        pl.col("trade_date").dt.strftime("%Y-%m").alias("month"),
    )


def regression_rows(frame: pl.DataFrame) -> list[dict]:
    rows = []
    for (month, code), group in frame.group_by(["month", "ts_code"]):
        value, status = adjusted_r_squared(group["daily_rv"].to_numpy(), group["market_daily_rv"].to_numpy())
        rows.append({"frequency": "daily", "aggregation": "month", "period": month,
                     "ts_code": code, "n": group.height, "adjusted_r_squared": value, "status": status})
    for code, group in frame.group_by("ts_code"):
        code = code[0] if isinstance(code, tuple) else code
        value, status = adjusted_r_squared(group["daily_rv"].to_numpy(), group["market_daily_rv"].to_numpy())
        rows.append({"frequency": "daily", "aggregation": "full_sample", "period": "all",
                     "ts_code": code, "n": group.height, "adjusted_r_squared": value, "status": status})
    return sorted(rows, key=lambda row: (row["aggregation"], row["period"], row["ts_code"]))


def monthly_rows(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        if row["aggregation"] == "month" and row["status"] == "estimated":
            grouped.setdefault(row["period"], []).append(float(row["adjusted_r_squared"]))
    return [{"period": month, "stock_count": len(values),
             "stock_equal_adjusted_r_squared": float(np.mean(values)),
             "std_across_stocks": float(np.std(values, ddof=1)) if len(values) > 1 else None}
            for month, values in sorted(grouped.items())]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/research_v3_author"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    daily_root = args.root / "observations_fixed81_daily"
    manifest = daily_root / "manifest.json"
    validation = daily_root / "validation.json"
    if not manifest.is_file() or not validation.is_file():
        raise SystemExit("validated canonical fixed81 daily observations are unavailable")
    if json.loads(validation.read_text()).get("status") != "passed":
        raise ValueError("daily observation validation did not pass")
    stock_paths = sorted(daily_root.glob("stock=*/observations.parquet"))
    if len(stock_paths) != 81:
        raise ValueError(f"expected 81 daily stock files, found {len(stock_paths)}")
    frames = [pl.read_parquet(path, columns=["trade_date", "ts_code", "daily_rv"]) for path in stock_paths]
    frame = paper_daily_frame(frames)
    rows = regression_rows(frame)
    monthly = monthly_rows(rows)
    values = np.asarray([row["stock_equal_adjusted_r_squared"] for row in monthly])
    summary = [{"frequency": "daily", "months": len(values),
                "mean_monthly_stock_equal_adjusted_r_squared": float(values.mean()),
                "std_over_monthly_stock_equal_adjusted_r_squared": float(values.std(ddof=1))}]
    output = args.output or args.root / "reports_current" / "daily_commonality"
    write_csv(output / "daily_commonality_regressions.csv", rows)
    write_csv(output / "daily_commonality_monthly.csv", monthly)
    write_csv(output / "daily_commonality_summary.csv", summary)
    svg_line_chart(output / "figure_4_daily_commonality.svg", "Monthly daily RV commonality",
                   {"daily": [(index, row["stock_equal_adjusted_r_squared"]) for index, row in enumerate(monthly)]},
                   "month index", "stock-equal adjusted R²")
    (output / "REPORT.md").write_text(
        "# Fixed81 daily commonality\n\n"
        "Following Eq. (5)-(6), each stock and calendar month's clipped daily RV level is regressed on "
        "the inclusive arithmetic-mean daily RV of the fixed 81-stock pool. The monthly statistic is "
        "the equal-stock mean adjusted R-squared; its time-series standard deviation and cross-stock "
        "dispersion are reported separately.\n", encoding="utf-8")
    atomic_json({"asset": "fixed81_daily_commonality_paper_rv", "stocks": len(stock_paths),
                 "monthly_rows": len(monthly), "input_manifest_hash": sha256(manifest),
                 "input_validation_hash": sha256(validation), "script_hash": sha256(Path(__file__))},
                output / "manifest.json")
    print(json.dumps({"output": str(output), "monthly_rows": len(monthly), "summary": summary[0]}))


if __name__ == "__main__":
    main()
