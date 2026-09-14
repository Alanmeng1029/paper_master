"""Reproduce Figure 8 with Eq. (5)-(6) commonality and OOS stock losses.

The old exploratory figure averaged monthly losses and monthly commonality.
This correction ranks stocks by a full-sample RV-level regression and averages
every common OOS observation within a stock before applying equal stock weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from correct_fixed81_slot_commonality import add_paper_rv
from generate_fixed81_commonality import adjusted_r_squared, observation_frame, svg_line_chart, write_csv
from intraday_volatility.evaluation import add_losses
from intraday_volatility.io import atomic_json


SCHEMES = ("single", "universal", "augmented")
LOSS_COLUMNS = ("single_minus_universal", "universal_minus_augmented", "single_minus_augmented")


def stock_commonality(frame: pl.DataFrame, horizon: int) -> list[dict]:
    use = add_paper_rv(frame)
    rows = []
    for code, group in use.group_by("ts_code"):
        code = code[0] if isinstance(code, tuple) else code
        value, status = adjusted_r_squared(group["rv"].to_numpy(), group["market_rv"].to_numpy())
        rows.append({"horizon_minutes": horizon, "ts_code": code, "n_commonality": group.height,
                     "adjusted_r_squared": value, "commonality_status": status})
    return sorted(rows, key=lambda row: row["ts_code"])


def assign_quintiles(rows: list[dict]) -> list[dict]:
    valid = [row.copy() for row in rows if row["commonality_status"] == "estimated"]
    valid.sort(key=lambda row: (row["adjusted_r_squared"], row["ts_code"]))
    n = len(valid)
    for rank, row in enumerate(valid, start=1):
        row["commonality_rank"] = rank
        row["quintile"] = min(5, int(np.ceil(rank * 5 / n)))
    return valid


def joined_oos_losses(root: Path, horizon: int) -> tuple[pl.DataFrame, dict[str, str]]:
    directory = root / "experiments_fixed81_zero_filtered" / f"horizon={horizon}" / "model=ols"
    paths = {scheme: directory / f"scheme={scheme}" / "predictions.parquet" for scheme in SCHEMES}
    absent = [str(path) for path in paths.values() if not path.is_file()]
    if absent:
        raise FileNotFoundError(f"missing OLS predictions for horizon={horizon}: {absent}")
    keys = ["trade_date", "target_trade_date", "ts_code", "session", "time_block", "window"]
    frames = {scheme: add_losses(pl.read_parquet(path)) for scheme, path in paths.items()}
    joined = frames["single"].select(keys + ["target_log_rv", "qlike"]).rename({"qlike": "single"})
    for scheme in ("universal", "augmented"):
        other = frames[scheme].select(keys + ["target_log_rv", "qlike"]).rename(
            {"target_log_rv": f"{scheme}_target", "qlike": scheme})
        joined = joined.join(other, on=keys, how="inner", validate="1:1")
        if not np.array_equal(joined["target_log_rv"].to_numpy(), joined[f"{scheme}_target"].to_numpy()):
            raise ValueError(f"target labels differ for {scheme}, horizon={horizon}")
        joined = joined.drop(f"{scheme}_target")
    expected = {scheme: frames[scheme].height for scheme in SCHEMES}
    expected_counts = set(expected.values())
    if len(expected_counts) != 1 or joined.height != next(iter(expected_counts)):
        raise ValueError(f"common OOS key intersection lost rows for horizon={horizon}: {expected}, joined={joined.height}")
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths.values()}
    return joined, hashes


def stock_oos_rows(losses: pl.DataFrame, ranked: list[dict]) -> list[dict]:
    means = (losses.group_by("ts_code")
             .agg(pl.len().alias("n_oos"), *[pl.col(scheme).mean().alias(f"qlike_{scheme}") for scheme in SCHEMES]))
    ranks = pl.DataFrame(ranked)
    result = means.join(ranks, on="ts_code", how="inner", validate="1:1").with_columns(
        (pl.col("qlike_single") - pl.col("qlike_universal")).alias("single_minus_universal"),
        (pl.col("qlike_universal") - pl.col("qlike_augmented")).alias("universal_minus_augmented"),
        (pl.col("qlike_single") - pl.col("qlike_augmented")).alias("single_minus_augmented"),
    ).sort("commonality_rank")
    return result.to_dicts()


def quintile_rows(stock_rows: list[dict]) -> list[dict]:
    frame = pl.DataFrame(stock_rows)
    aggregated = (frame.group_by(["horizon_minutes", "quintile"])
                  .agg(pl.len().alias("stocks"), pl.col("n_oos").sum().alias("oos_rows"),
                       pl.col("adjusted_r_squared").mean().alias("mean_adjusted_r_squared"),
                       *[pl.col(column).mean().alias(column) for column in LOSS_COLUMNS])
                  .sort(["horizon_minutes", "quintile"]))
    return aggregated.to_dicts()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/research_v3_author"))
    parser.add_argument("--horizons", type=int, nargs="+", default=[10, 30, 60])
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/research_v3_author/reports_current/figure8_corrected"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    all_stocks: list[dict] = []
    fingerprints: dict[str, str] = {}
    for horizon in args.horizons:
        frame = observation_frame(args.root, horizon)
        ranked = assign_quintiles(stock_commonality(frame, horizon))
        losses, hashes = joined_oos_losses(args.root, horizon)
        all_stocks.extend(stock_oos_rows(losses, ranked))
        fingerprints.update(hashes)
        obs_manifest = args.root / "observations_fixed81_zero_flags" / f"horizon={horizon}" / "manifest.json"
        fingerprints[str(obs_manifest)] = hashlib.sha256(obs_manifest.read_bytes()).hexdigest()
    summary = quintile_rows(all_stocks)
    write_csv(args.output / "stock_commonality_and_oos_qlike.csv", all_stocks)
    write_csv(args.output / "quintile_summary.csv", summary)

    for horizon in args.horizons:
        series = {}
        for column in LOSS_COLUMNS:
            rows = [row for row in summary if row["horizon_minutes"] == horizon]
            series[column] = [(row["quintile"], row[column]) for row in rows]
        svg_line_chart(args.output / f"figure_8_{horizon}m.svg",
                       f"OLS QLIKE improvement by RV commonality: {horizon}-minute",
                       series, "commonality quintile", "QLIKE reduction")
    atomic_json({"asset": "fixed81_figure8_paper_rv_corrected", "horizons": args.horizons,
                 "commonality": "full-sample per-stock adjusted R2 in clipped RV levels; Eq. (5)-(6) arithmetic market RV",
                 "loss_weighting": "common OOS keys; observation-equal within stock; stock-equal within quintile",
                 "quintiles": "ascending commonality; deterministic ts_code tie break; ceil(rank*5/N)",
                 "inputs": fingerprints, "script_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                args.output / "manifest.json")
    (args.output / "REPORT.md").write_text(
        "# Corrected Figure 8\n\n"
        "Commonality follows Eq. (5)-(6): each stock's available clipped RV level is regressed on the "
        "contemporaneous arithmetic mean RV of the fixed 81-stock pool over the full observation sample. "
        "Stocks are ranked from low to high commonality with a deterministic code tie break. OOS QLIKE is "
        "averaged over every common prediction observation within each stock, then equally across stocks in a quintile. "
        "This supersedes the exploratory monthly-first log-RV ranking figure.\n",
        encoding="utf-8")
    print(json.dumps({"output": str(args.output), "stock_rows": len(all_stocks), "summary_rows": len(summary)}))


if __name__ == "__main__":
    main()
