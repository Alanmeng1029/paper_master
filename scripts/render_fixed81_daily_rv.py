"""Render the A-share counterpart of the paper's daily log-RV Figure 2."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from intraday_volatility.io import atomic_json


ROOT = Path("artifacts/research_v3_author")
INPUT = ROOT / "observations_fixed81_daily"
OUTPUT = ROOT / "reports_current/figure2_daily_rv"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


validation_path = INPUT / "validation.json"
validation = json.loads(validation_path.read_text())
if validation.get("status") != "passed":
    raise SystemExit("canonical daily observations are not validated")

paths = sorted(INPUT.glob("stock=*/observations.parquet"))
if len(paths) != 81:
    raise SystemExit(f"expected 81 daily stock files, found {len(paths)}")
frame = pl.concat(
    [
        pl.read_parquet(
            path, columns=["trade_date", "ts_code", "daily_log_rv", "rv_zero_before_clip"]
        )
        for path in paths
    ]
)
counts = frame.group_by("trade_date").len()
if counts.height != 2101 or counts["len"].min() != 81 or counts["len"].max() != 81:
    raise ValueError("daily Figure 2 requires a complete 81-stock by 2,101-day grid")
if not frame["daily_log_rv"].is_finite().all():
    raise ValueError("nonfinite daily log RV")

summary = (
    frame.group_by("trade_date")
    .agg(
        pl.col("daily_log_rv").mean().alias("cross_sectional_mean"),
        pl.col("daily_log_rv").quantile(0.05).alias("p05"),
        pl.col("daily_log_rv").quantile(0.25).alias("p25"),
        pl.col("daily_log_rv").quantile(0.75).alias("p75"),
        pl.col("daily_log_rv").quantile(0.95).alias("p95"),
    )
    .sort("trade_date")
)
zero_counts = (
    frame.group_by("trade_date")
    .agg(pl.col("rv_zero_before_clip").sum().alias("zero_rv_stocks"))
    .sort("trade_date")
)
summary = summary.join(zero_counts, on="trade_date", how="left", validate="1:1")
if not (
    (summary["p05"] <= summary["p25"]).all()
    and (summary["p25"] <= summary["p75"]).all()
    and (summary["p75"] <= summary["p95"]).all()
):
    raise ValueError("invalid cross-sectional quantile order")

OUTPUT.mkdir(parents=True, exist_ok=True)
summary.write_csv(OUTPUT / "daily_log_rv_cross_section.csv")
x = summary["trade_date"].to_numpy()
fig, ax = plt.subplots(figsize=(12, 5.2), constrained_layout=True)
ax.fill_between(x, summary["p05"], summary["p95"], color="#d95f5f", alpha=0.24, label="5th–95th percentile")
ax.fill_between(x, summary["p25"], summary["p75"], color="#55a868", alpha=0.46, label="25th–75th percentile")
ax.plot(x, summary["cross_sectional_mean"], color="#2f5aa8", linewidth=1.15, label="Cross-sectional mean")
ax.set_title("Daily realized volatility across the fixed 81-stock A-share universe")
ax.set_xlabel("Trading date")
ax.set_ylabel("Daily realized volatility (log)")
ax.grid(axis="y", color="#d9d9d9", linewidth=0.6, alpha=0.7)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper right", frameon=False, ncol=3)
fig.savefig(OUTPUT / "figure_2_daily_log_rv_full_range.png", dpi=220)
fig.savefig(OUTPUT / "figure_2_daily_log_rv_full_range.svg")
extreme = summary.sort("p05").row(0, named=True)
ax.set_ylim(-11.8, -3.5)
ax.annotate(
    f'{extreme["trade_date"]}: p05={extreme["p05"]:.2f}; '
    f'{extreme["zero_rv_stocks"]} zero-RV stocks',
    xy=(extreme["trade_date"], -11.72),
    xytext=(35, 28),
    textcoords="offset points",
    fontsize=8.5,
    color="#8b1a1a",
    arrowprops={"arrowstyle": "-|>", "color": "#8b1a1a", "linewidth": 0.8},
)
fig.savefig(OUTPUT / "figure_2_daily_log_rv.png", dpi=220)
fig.savefig(OUTPUT / "figure_2_daily_log_rv.svg")
plt.close(fig)

atomic_json(
    {
        "asset": "fixed81_figure_2_daily_log_rv",
        "stocks": 81,
        "days": summary.height,
        "first_date": str(summary["trade_date"][0]),
        "last_date": str(summary["trade_date"][-1]),
        "definition": "blue mean; green p25-p75; red p05-p95 across stocks for each day",
        "display_range": "main figure limits y to [-11.8,-3.5] and explicitly annotates the extreme zero-RV day; full-range figure is retained",
        "most_extreme_day": {
            "trade_date": str(extreme["trade_date"]),
            "p05": extreme["p05"],
            "zero_rv_stocks": extreme["zero_rv_stocks"],
        },
        "inputs": {str(path): sha256(path) for path in [validation_path, *paths]},
        "script_hash": sha256(Path(__file__)),
    },
    OUTPUT / "manifest.json",
)
print(json.dumps({"output": str(OUTPUT), "stocks": 81, "days": summary.height}))
