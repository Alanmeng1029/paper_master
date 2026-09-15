"""Build the complete audited fixed81 Intraday2Daily statistical-loss panel."""
from __future__ import annotations

from itertools import combinations
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from intraday_volatility.evaluation import add_losses, align_predictions, daily_losses, dm_test, model_confidence_set
from intraday_volatility.io import atomic_json, atomic_parquet


ROOT = Path("artifacts/research_v3_author")
OUTPUT = ROOT / "reports_current/intraday2daily_full"
TASKS = ("intraday10m2daily", "intraday30m2daily", "intraday60m2daily")
MODEL_SCHEMES = {
    "har": ("single", "universal", "augmented"),
    "ols": ("single", "universal", "augmented"),
    "lasso": ("single", "universal"),
    "xgboost": ("single", "universal", "augmented"),
    "mlp": ("universal", "augmented"),
    "lstm": ("universal", "augmented"),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_realized_utility(frame: pl.DataFrame, sharpe_ratio: float = 0.4, gamma: float = 2.0) -> pl.DataFrame:
    error = frame["target_log_rv"].to_numpy() - frame["prediction_log_rv"].to_numpy()
    with np.errstate(over="raise", invalid="raise"):
        ru = 100.0 * (
            sharpe_ratio**2 / gamma * np.exp(error / 2.0)
            - sharpe_ratio**2 / (2.0 * gamma) * np.exp(error)
        )
    if not np.isfinite(ru).all():
        raise ValueError("nonfinite realized utility; no clipping or silent row removal permitted")
    return frame.with_columns(pl.Series("ru_percent", ru))


perfect = pl.DataFrame({"target_log_rv": [0.0], "prediction_log_rv": [0.0]})
if not np.isclose(add_realized_utility(perfect)["ru_percent"][0], 4.0, rtol=0.0, atol=1e-15):
    raise AssertionError("perfect-forecast RU anchor must equal 4 percent")


OUTPUT.mkdir(parents=True, exist_ok=True)
inputs: dict[str, str] = {}
summaries = []
dm_results = []
alignment_by_task = {}
mcs_by_task = {}

for task in TASKS:
    frames = {}
    for model, schemes in MODEL_SCHEMES.items():
        for scheme in schemes:
            name = f"{model}_{scheme}"
            run = ROOT / "experiments_fixed81_nextday" / f"task={task}" / f"model={model}" / f"scheme={scheme}"
            paths = [run / filename for filename in ("manifest.json", "validation.json", "predictions.parquet")]
            if not all(path.is_file() for path in paths):
                raise SystemExit(f"incomplete Intraday2Daily run: {run}")
            manifest = json.loads(paths[0].read_text())
            validation = json.loads(paths[1].read_text())
            if manifest.get("bounded") or validation.get("bounded") or validation.get("status") != "passed":
                raise SystemExit(f"unvalidated or bounded Intraday2Daily run: {run}")
            frame = add_realized_utility(add_losses(pl.read_parquet(paths[2])))
            frames[name] = frame
            inputs.update({str(path): digest(path) for path in paths})
            stocks = frame.group_by("ts_code").agg(pl.col("qlike", "log_mse", "ru_percent").mean())
            summaries.append(
                {
                    "task": task,
                    "model": model,
                    "scheme": scheme,
                    "rows": frame.height,
                    "stock_equal_qlike": float(stocks["qlike"].mean()),
                    "stock_median_qlike": float(stocks["qlike"].median()),
                    "stock_p90_qlike": float(stocks["qlike"].quantile(0.9)),
                    "stock_equal_log_mse": float(stocks["log_mse"].mean()),
                    "stock_equal_ru_percent": float(stocks["ru_percent"].mean()),
                }
            )

    names = sorted(frames)
    aligned, alignment = align_predictions(frames, keys=["trade_date", "ts_code"])
    alignment_by_task[task] = alignment
    daily_by_metric = {metric: daily_losses(aligned, names, loss=metric) for metric in ("qlike", "log_mse")}
    for left, right in combinations(names, 2):
        for metric, day in daily_by_metric.items():
            difference = day[f"{left}__{metric}"].to_numpy() - day[f"{right}__{metric}"].to_numpy()
            dm_results.append(
                {
                    "task": task,
                    "left": left,
                    "right": right,
                    "metric": metric,
                    "negative_favors": "left",
                    **dm_test(difference, bandwidth=5),
                }
            )
    qlike_columns = [f"{name}__qlike" for name in names]
    mcs = model_confidence_set(
        daily_by_metric["qlike"].select(qlike_columns).to_numpy(),
        names,
        size=0.05,
        reps=5000,
        block_size=5,
        seed=42,
    )
    mcs_by_task[task] = mcs
    atomic_json(mcs, OUTPUT / f"mcs_{task}.json")
    atomic_parquet(daily_by_metric["qlike"], OUTPUT / f"daily_qlike_{task}.parquet")

table = pl.DataFrame(summaries).sort(["task", "stock_equal_qlike"])
table.write_csv(OUTPUT / "summary.csv")
atomic_json(dm_results, OUTPUT / "dm_tests.json")
atomic_json(
    {
        "asset": "fixed81_intraday2daily_full",
        "runs": len(summaries),
        "defined_cells": 45,
        "paper_cells": 48,
        "intentional_blanks": [f"{task}_lasso_augmented" for task in TASKS],
        "alignment": alignment_by_task,
        "summary_weighting": "mean over OOS observations within stock, then equal stock weights",
        "dm": "daily stock-equal losses; Bartlett HAC bandwidth 5 days; two-sided unadjusted p-values",
        "mcs": "daily stock-equal QLIKE; range statistic; circular blocks of 5 days; 5000 draws; seed42; size 0.05",
        "realized_utility": "Equation 21; SR 0.4; gamma 2; percentage of wealth; mean within stock then equal stock weights; no transaction costs",
        "inputs": inputs,
        "evaluator_hash": digest(Path("src/intraday_volatility/evaluation.py")),
        "script_hash": digest(Path(__file__)),
    },
    OUTPUT / "manifest.json",
)

lines = [
    "# Fixed81 Intraday2Daily full statistical-loss panel",
    "",
    "All 45 defined runs use the same 87,388 next-day daily-RV keys and passed independent validation. The three Augmented LASSO cells remain intentionally blank because the current preregistered workflow has no auditable author entry point for that specification.",
    "",
]
for task in TASKS:
    lines.extend(
        [
            f"## {task}",
            "",
            "| Rank | Model | Scheme | Stock-equal QLIKE | Median stock QLIKE | P90 stock QLIKE | Stock-equal log MSE | RU (%) |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    rows = table.filter(pl.col("task") == task).to_dicts()
    for rank, row in enumerate(rows, 1):
        lines.append(
            f'| {rank} | {row["model"]} | {row["scheme"]} | {row["stock_equal_qlike"]:.6f} | '
            f'{row["stock_median_qlike"]:.6f} | {row["stock_p90_qlike"]:.6f} | '
            f'{row["stock_equal_log_mse"]:.6f} | {row["stock_equal_ru_percent"]:.6f} |'
        )
    lines.extend(["", "5% QLIKE MCS: " + ", ".join(mcs_by_task[task]["included"]), ""])

lines.extend(
    [
        "The MCS is conditional on the 15 defined candidates per task and changes if the candidate set changes. Pairwise DM p-values are two-sided and unadjusted. Extreme linear-model QLIKE values are retained without clipping or row deletion.",
        "Because several linear candidates have enormous, highly variable QLIKE tails, the MCS retains many models with poor average loss. Interpret inclusion together with the reported mean, median, and P90 losses; inclusion is not a winner label.",
        "",
    ]
)
(OUTPUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"output": str(OUTPUT), "runs": len(summaries), "mcs": mcs_by_task}))
