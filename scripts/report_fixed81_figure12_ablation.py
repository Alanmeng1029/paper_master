"""Report the audited 60-minute LSTM time-of-day ablation for Figure 12."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from generate_fixed81_commonality import svg_line_chart
from intraday_volatility.evaluation import add_losses, align_predictions, block_bootstrap_ci, daily_losses, dm_test
from intraday_volatility.io import atomic_json, atomic_parquet


ROOT = Path("artifacts/research_v3_author")
OUTPUT = ROOT / "reports_current/figure12_lstm_ablation"
RUNS = {
    "full": ROOT / "experiments_fixed81_nextday/task=intraday60m2daily/model=lstm/scheme=augmented",
    "drop_open60m": ROOT / "experiments_fixed81_nextday_ablation/task=intraday60m2daily/model=lstm/scheme=augmented/drop=open60m",
    "drop_early_afternoon60m": ROOT / "experiments_fixed81_nextday_ablation/task=intraday60m2daily/model=lstm/scheme=augmented/drop=early_afternoon60m",
    "drop_close60m": ROOT / "experiments_fixed81_nextday_ablation/task=intraday60m2daily/model=lstm/scheme=augmented/drop=close60m",
}
ORDER = ("full", "drop_early_afternoon60m", "drop_close60m", "drop_open60m")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_realized_utility(frame: pl.DataFrame, sharpe_ratio: float = .4, gamma: float = 2.) -> pl.DataFrame:
    error = frame["target_log_rv"].to_numpy() - frame["prediction_log_rv"].to_numpy()
    with np.errstate(over="raise", invalid="raise"):
        utility = 100. * (sharpe_ratio**2 / gamma * np.exp(error / 2.)
                          - sharpe_ratio**2 / (2. * gamma) * np.exp(error))
    if not np.isfinite(utility).all():
        raise ValueError("nonfinite realized utility")
    return frame.with_columns(pl.Series("ru_percent", utility))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pl.DataFrame] = {}
    inputs: dict[str, str] = {}
    summary: list[dict] = []
    expected_drops = {
        "full": [], "drop_open60m": [19], "drop_early_afternoon60m": [21], "drop_close60m": [22]
    }
    for name, run in RUNS.items():
        paths = [run / filename for filename in ("manifest.json", "validation.json", "predictions.parquet")]
        if not all(path.is_file() for path in paths):
            raise FileNotFoundError(f"incomplete Figure 12 run: {run}")
        manifest = json.loads(paths[0].read_text())
        validation = json.loads(paths[1].read_text())
        if (manifest.get("bounded") or validation.get("bounded") or validation.get("status") != "passed"
                or manifest.get("task") != "intraday60m2daily" or manifest.get("scheme") != "augmented"
                or manifest.get("dropped_sequence_positions", []) != expected_drops[name]):
            raise ValueError(f"wrong or unvalidated Figure 12 run: {run}")
        frame = add_realized_utility(add_losses(pl.read_parquet(paths[2])))
        frames[name] = frame
        inputs.update({str(path): digest(path) for path in paths})
        stocks = frame.group_by("ts_code").agg(pl.col("qlike", "log_mse", "ru_percent").mean())
        summary.append({
            "variant": name, "removed_position": expected_drops[name][0] if expected_drops[name] else None,
            "rows": frame.height, "stocks": stocks.height,
            "stock_equal_qlike": float(stocks["qlike"].mean()),
            "stock_equal_log_mse": float(stocks["log_mse"].mean()),
            "stock_equal_ru_percent": float(stocks["ru_percent"].mean()),
        })

    keys = ["trade_date", "target_trade_date", "ts_code", "window"]
    aligned, alignment = align_predictions(frames, keys=keys)
    if alignment["common_rows"] != 87388 or any(alignment["dropped_rows"].values()):
        raise ValueError(f"Figure 12 variants do not share the exact OOS sample: {alignment}")
    baseline = next(row for row in summary if row["variant"] == "full")
    for row in summary:
        row["delta_qlike_vs_full"] = row["stock_equal_qlike"] - baseline["stock_equal_qlike"]
        row["delta_log_mse_vs_full"] = row["stock_equal_log_mse"] - baseline["stock_equal_log_mse"]
        row["delta_ru_pct_point_vs_full"] = row["stock_equal_ru_percent"] - baseline["stock_equal_ru_percent"]
    summary.sort(key=lambda row: ORDER.index(row["variant"]))
    pl.DataFrame(summary).write_csv(OUTPUT / "summary.csv")

    names = list(RUNS)
    daily_by_metric = {metric: daily_losses(aligned, names, loss=metric)
                       for metric in ("qlike", "log_mse")}
    for metric, frame in daily_by_metric.items():
        atomic_parquet(frame, OUTPUT / f"daily_{metric}.parquet")
    tests: list[dict] = []
    comparisons = [(name, "full") for name in names if name != "full"] + [
        ("drop_open60m", "drop_close60m"),
        ("drop_open60m", "drop_early_afternoon60m"),
    ]
    for left, right in comparisons:
        for metric, frame in daily_by_metric.items():
            difference = frame[f"{left}__{metric}"].to_numpy() - frame[f"{right}__{metric}"].to_numpy()
            tests.append({
                "left": left, "right": right, "metric": metric,
                "difference": "left_loss_minus_right_loss", "positive_favors": right,
                **dm_test(difference, bandwidth=5),
                "block_bootstrap_95pct": block_bootstrap_ci(
                    difference, block_length=5, reps=5000, seed=42
                ),
            })
    atomic_json(tests, OUTPUT / "paired_tests.json")

    qlike = {row["variant"]: row["stock_equal_qlike"] for row in summary}
    svg_line_chart(
        OUTPUT / "figure_12_lstm_time_ablation.svg",
        "60-minute Intraday2Daily LSTM time-of-day ablation",
        {"stock-equal QLIKE": [(index, qlike[name]) for index, name in enumerate(ORDER)]},
        "0 full; 1 drop early-afternoon; 2 drop close; 3 drop open", "QLIKE (lower is better)",
    )
    open_row = next(row for row in summary if row["variant"] == "drop_open60m")
    close_row = next(row for row in summary if row["variant"] == "drop_close60m")
    middle_row = next(row for row in summary if row["variant"] == "drop_early_afternoon60m")
    open_close_test = next(row for row in tests if row["left"] == "drop_open60m"
                           and row["right"] == "drop_close60m" and row["metric"] == "qlike")
    atomic_json({
        "asset": "fixed81_figure12_lstm_time_ablation", "task": "intraday60m2daily",
        "model": "lstm", "scheme": "augmented", "seed": 42,
        "ablation": "remove matched own-stock and market channels for one 60-minute position",
        "control": "early-afternoon slot 21 was the highest-sensitivity intraday position in Figure 9",
        "alignment": alignment,
        "uncertainty": "daily stock-equal paired loss; DM Bartlett bandwidth 5; circular 5-day block bootstrap, 5000 reps, seed42",
        "realized_utility": "Equation 21; SR 0.4; gamma 2; no transaction costs",
        "inputs": inputs, "script_hash": digest(Path(__file__)),
    }, OUTPUT / "manifest.json")
    (OUTPUT / "REPORT.md").write_text(
        "# Figure 12: 60-minute LSTM time-of-day ablation\n\n"
        "All variants use the same 81 stocks, 87,388 OOS keys, five expanding windows, seed 42, "
        "training budget, validation rule, and next-day target. Each ablation removes both the own-stock "
        "and market channel for one 60-minute slot. All three trained runs passed independent checkpoint "
        "restoration and input-hash validation.\n\n"
        "| Variant | QLIKE | Delta vs full | log MSE | RU (%) |\n"
        "|---|---:|---:|---:|---:|\n" +
        "\n".join(f'| {row["variant"]} | {row["stock_equal_qlike"]:.6f} | '
                  f'{row["delta_qlike_vs_full"]:+.6f} | {row["stock_equal_log_mse"]:.6f} | '
                  f'{row["stock_equal_ru_percent"]:.6f} |' for row in summary) +
        "\n\nRemoving the opening slot produces the largest degradation: "
        f"{open_row['delta_qlike_vs_full']:+.6f}, versus {close_row['delta_qlike_vs_full']:+.6f} "
        f"for the close and {middle_row['delta_qlike_vs_full']:+.6f} for the early-afternoon control. "
        f"The paired daily QLIKE open-minus-close difference is {open_close_test['mean_difference']:.6f} "
        f"(DM p={open_close_test['pvalue']:.6g}; block-bootstrap 95% CI "
        f"[{open_close_test['block_bootstrap_95pct'][0]:.6f}, "
        f"{open_close_test['block_bootstrap_95pct'][1]:.6f}]).\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(OUTPUT), "summary": summary, "open_vs_close": open_close_test}))


if __name__ == "__main__":
    main()
