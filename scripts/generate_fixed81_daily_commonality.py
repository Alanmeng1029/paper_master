"""Daily fixed81 commonality using the same stock-level regression as intraday."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import polars as pl


def adjusted_r_squared(y: np.ndarray, x: np.ndarray) -> float | None:
    keep = np.isfinite(y) & np.isfinite(x)
    y, x = y[keep], x[keep]
    if len(y) < 3:
        return None
    total = float(((y - y.mean()) ** 2).sum())
    denominator = float(((x - x.mean()) ** 2).sum())
    if total <= np.finfo(float).eps or denominator <= np.finfo(float).eps:
        return None
    beta = float(((x - x.mean()) @ (y - y.mean())) / denominator)
    r2 = 1.0 - float(((y - y.mean() - beta * (x - x.mean())) ** 2).sum()) / total
    return 1.0 - (1.0 - r2) * (len(y) - 1) / (len(y) - 2)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, default=Path("artifacts/research_v3_author"))
parser.add_argument("--output", type=Path)
args = parser.parse_args()

daily_root = args.root / "observations_fixed81_daily"
manifest = daily_root / "manifest.json"
if not manifest.is_file():
    raise SystemExit("canonical fixed81 daily observations are unavailable")
market = pl.read_parquet(daily_root / "market_observations.parquet")
rows: list[dict] = []
for stock_path in sorted(daily_root.glob("stock=*/observations.parquet")):
    stock = pl.read_parquet(stock_path).join(market, on="trade_date", how="inner", validate="1:1")
    stock = stock.with_columns(pl.col("trade_date").dt.strftime("%Y-%m").alias("month"))
    for month, group in stock.group_by("month"):
        value = adjusted_r_squared(group["daily_log_rv"].to_numpy(), group["market_daily_log_rv"].to_numpy())
        rows.append({"frequency": "daily", "aggregation": "month", "period": month[0],
                     "ts_code": group["ts_code"][0], "n": group.height,
                     "adjusted_r_squared": value, "status": "estimated" if value is not None else "undefined"})
    value = adjusted_r_squared(stock["daily_log_rv"].to_numpy(), stock["market_daily_log_rv"].to_numpy())
    rows.append({"frequency": "daily", "aggregation": "full_sample", "period": "all",
                 "ts_code": stock["ts_code"][0], "n": stock.height,
                 "adjusted_r_squared": value, "status": "estimated" if value is not None else "undefined"})
estimated = [row for row in rows if row["aggregation"] == "month" and row["status"] == "estimated"]
month_values: dict[str, list[float]] = {}
for row in estimated:
    month_values.setdefault(row["period"], []).append(float(row["adjusted_r_squared"]))
monthly = [{"period": month, "stock_count": len(values), "stock_equal_adjusted_r_squared": float(np.mean(values))}
           for month, values in sorted(month_values.items())]
series = np.asarray([row["stock_equal_adjusted_r_squared"] for row in monthly], dtype=float)
summary = [{"frequency": "daily", "months": len(series), "mean_monthly_stock_equal_adjusted_r_squared": float(series.mean()),
            "std_monthly_stock_equal_adjusted_r_squared": float(series.std(ddof=1)) if len(series) > 1 else None}]
output = args.output or args.root / "reports_current" / "daily_commonality"
write_csv(output / "daily_commonality_regressions.csv", rows)
write_csv(output / "daily_commonality_monthly.csv", monthly)
write_csv(output / "daily_commonality_summary.csv", summary)
(output / "REPORT.md").write_text(
    "# Fixed81 daily commonality\n\n"
    "For each stock and calendar month, daily log RV is regressed on the inclusive fixed81 daily market log RV. "
    "The comparison statistic is the stock-equal monthly adjusted R-squared; its time-series standard deviation is reported separately.\n",
    encoding="utf-8",
)
(output / "manifest.json").write_text(json.dumps({"asset": "fixed81_daily_commonality", "input_manifest": str(manifest),
                                                     "stocks": len(list(daily_root.glob("stock=*/observations.parquet"))),
                                                     "monthly_rows": len(monthly)}, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"output": str(output), "monthly_rows": len(monthly)}))
