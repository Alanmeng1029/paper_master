"""Complete the daily panels of paper Figures 7 and 8 without retraining.

Figure 7 reports monthly stock-equal OLS QLIKE reductions. Figure 8 ranks
stocks by full-sample daily RV-level commonality and reports stock-equal OOS
QLIKE reductions by quintile. All three schemes share exactly the same OOS
keys and labels; a mismatch is an error rather than an implicit intersection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from generate_fixed81_commonality import svg_line_chart, write_csv
from intraday_volatility.io import atomic_json


SCHEMES = ("single", "universal", "augmented")
COMPARISONS = (
    ("single_minus_universal", "single", "universal"),
    ("universal_minus_augmented", "universal", "augmented"),
    ("single_minus_augmented", "single", "augmented"),
)
KEYS = ["trade_date", "target_trade_date", "ts_code", "window"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_qlike(frame: pl.DataFrame) -> pl.DataFrame:
    difference = frame["target_log_rv"].to_numpy() - frame["prediction_log_rv"].to_numpy()
    with np.errstate(over="raise", invalid="raise"):
        qlike = np.expm1(difference) - difference
    if not np.isfinite(qlike).all():
        raise ValueError("nonfinite QLIKE")
    return frame.with_columns(pl.Series("qlike", qlike))


def aligned_losses(root: Path) -> tuple[pl.DataFrame, dict[str, str]]:
    model_root = root / "experiments_fixed81_nextday/task=daily2daily/model=ols"
    paths = {scheme: model_root / f"scheme={scheme}/predictions.parquet" for scheme in SCHEMES}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing daily OLS predictions: {missing}")
    frames = {scheme: add_qlike(pl.read_parquet(path)) for scheme, path in paths.items()}
    for scheme, frame in frames.items():
        if frame.unique(KEYS).height != frame.height:
            raise ValueError(f"duplicate OOS keys in {scheme}")
    joined = frames["single"].select(KEYS + ["target_log_rv", "qlike"]).rename({"qlike": "single"})
    for scheme in ("universal", "augmented"):
        other = frames[scheme].select(KEYS + ["target_log_rv", "qlike"]).rename(
            {"target_log_rv": f"{scheme}_target", "qlike": scheme}
        )
        joined = joined.join(other, on=KEYS, how="inner", validate="1:1")
        if not np.array_equal(joined["target_log_rv"].to_numpy(), joined[f"{scheme}_target"].to_numpy()):
            raise ValueError(f"target labels differ for {scheme}")
        joined = joined.drop(f"{scheme}_target")
    counts = {scheme: frame.height for scheme, frame in frames.items()}
    if len(set(counts.values())) != 1 or joined.height != next(iter(counts.values())):
        raise ValueError(f"daily OOS keys differ: {counts}, joined={joined.height}")
    return joined.sort(KEYS), {str(path): digest(path) for path in paths.values()}


def figure7_rows(losses: pl.DataFrame) -> list[dict]:
    monthly = (
        losses.with_columns(pl.col("target_trade_date").dt.strftime("%Y-%m").alias("month"))
        .group_by(["month", "ts_code"])
        .agg(*[pl.col(scheme).mean().alias(scheme) for scheme in SCHEMES])
        .group_by("month")
        .agg(pl.len().alias("stocks"), *[pl.col(scheme).mean().alias(scheme) for scheme in SCHEMES])
        .sort("month")
    )
    rows: list[dict] = []
    for row in monthly.iter_rows(named=True):
        for name, left, right in COMPARISONS:
            rows.append({"frequency": "daily", "period": row["month"], "stocks": row["stocks"],
                         "comparison": name, "qlike_reduction": float(row[left] - row[right])})
    return rows


def commonality_rows(path: Path) -> list[dict]:
    frame = pl.read_csv(path).filter(
        (pl.col("aggregation") == "full_sample") & (pl.col("status") == "estimated")
    ).select("ts_code", "n", "adjusted_r_squared").sort(["adjusted_r_squared", "ts_code"])
    if frame.height != 81 or frame["ts_code"].n_unique() != 81:
        raise ValueError(f"expected 81 estimated daily commonality rows, found {frame.height}")
    rows = frame.to_dicts()
    for rank, row in enumerate(rows, start=1):
        row["commonality_rank"] = rank
        row["quintile"] = min(5, int(np.ceil(rank * 5 / len(rows))))
    return rows


def figure8_rows(losses: pl.DataFrame, commonality: list[dict]) -> tuple[list[dict], list[dict]]:
    stock = losses.group_by("ts_code").agg(
        pl.len().alias("n_oos"), *[pl.col(scheme).mean().alias(f"qlike_{scheme}") for scheme in SCHEMES]
    ).join(pl.DataFrame(commonality), on="ts_code", how="inner", validate="1:1")
    if stock.height != 81:
        raise ValueError(f"commonality/prediction stock mismatch: {stock.height}")
    stock = stock.with_columns(*[
        (pl.col(f"qlike_{left}") - pl.col(f"qlike_{right}")).alias(name)
        for name, left, right in COMPARISONS
    ]).sort("commonality_rank")
    summary = stock.group_by("quintile").agg(
        pl.len().alias("stocks"),
        pl.col("n_oos").sum().alias("oos_rows"),
        pl.col("adjusted_r_squared").mean().alias("mean_adjusted_r_squared"),
        *[pl.col(name).mean().alias(name) for name, _, _ in COMPARISONS],
    ).sort("quintile")
    return stock.to_dicts(), summary.to_dicts()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/research_v3_author"))
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/research_v3_author/reports_current/figures7_8_daily"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    commonality_path = args.root / "reports_current/daily_commonality/daily_commonality_regressions.csv"
    if not commonality_path.is_file():
        raise FileNotFoundError("validated daily commonality report is unavailable")

    losses, inputs = aligned_losses(args.root)
    figure7 = figure7_rows(losses)
    stock, figure8 = figure8_rows(losses, commonality_rows(commonality_path))
    write_csv(args.output / "figure_7_daily_monthly_qlike.csv", figure7)
    write_csv(args.output / "figure_8_daily_stock_detail.csv", stock)
    write_csv(args.output / "figure_8_daily_quintiles.csv", figure8)

    months = sorted({row["period"] for row in figure7})
    svg_line_chart(
        args.output / "figure_7_daily.svg", "Daily2Daily OLS monthly QLIKE improvements",
        {name: [(months.index(row["period"]), row["qlike_reduction"]) for row in figure7
                if row["comparison"] == name] for name, _, _ in COMPARISONS},
        "calendar month index", "QLIKE reduction",
    )
    svg_line_chart(
        args.output / "figure_8_daily.svg", "Daily2Daily OLS improvement by RV commonality",
        {name: [(row["quintile"], row[name]) for row in figure8] for name, _, _ in COMPARISONS},
        "commonality quintile", "QLIKE reduction",
    )
    inputs[str(commonality_path)] = digest(commonality_path)
    atomic_json({
        "asset": "fixed81_daily_figures7_8", "training": "none; existing OOS predictions only",
        "oos_rows": losses.height, "stocks": losses["ts_code"].n_unique(),
        "figure7_weighting": "observation-equal within stock-month, stock-equal within month",
        "figure8_weighting": "observation-equal within stock, stock-equal within commonality quintile",
        "commonality": "full-sample per-stock adjusted R2 in clipped daily RV levels",
        "inputs": inputs, "script_hash": digest(Path(__file__)),
    }, args.output / "manifest.json")
    monthly_means = {
        name: float(np.mean([row["qlike_reduction"] for row in figure7 if row["comparison"] == name]))
        for name, _, _ in COMPARISONS
    }
    augmented_by_quintile = [row["universal_minus_augmented"] for row in figure8]
    worst = min(figure7, key=lambda row: row["qlike_reduction"])
    (args.output / "REPORT.md").write_text(
        "# Daily panels for Figures 7 and 8\n\n"
        "These panels use the completed Daily2Daily OLS OOS predictions and do not retrain a model. "
        "Figure 7 is stock-equal by target calendar month. Figure 8 ranks the 81 stocks using the "
        "existing full-sample daily RV-level adjusted R-squared, then averages OOS QLIKE within stock "
        "and equally across stocks in each quintile. Positive reductions favor the model on the right "
        "side of each comparison name.\n\n"
        "## Result\n\n"
        f"The mean monthly Universal-minus-Augmented reduction is {monthly_means['universal_minus_augmented']:.6f}. "
        f"Across commonality quintiles it ranges from {min(augmented_by_quintile):.6f} to "
        f"{max(augmented_by_quintile):.6f} and is not monotone. The largest negative monthly value is "
        f"{worst['qlike_reduction']:.6f} for {worst['comparison']} in {worst['period']}; it is retained "
        "rather than clipped because it is a genuine OOS QLIKE tail observation.\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "oos_rows": losses.height,
                      "figure7_rows": len(figure7), "figure8_rows": len(figure8)}))


if __name__ == "__main__":
    main()
