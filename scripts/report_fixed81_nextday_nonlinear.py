"""Compare audited next-day LSTM, MLP, and XGBoost forecasts."""
from __future__ import annotations

from itertools import combinations
import hashlib
import json
from pathlib import Path

import polars as pl

from intraday_volatility.evaluation import (
    add_losses,
    align_predictions,
    daily_losses,
    dm_test,
    model_confidence_set,
)
from intraday_volatility.io import atomic_json, atomic_parquet


ROOT = Path("artifacts/research_v3_author")
OUTPUT = ROOT / "reports_current/nextday_nonlinear"
TASKS = ("daily2daily", "intraday10m2daily", "intraday30m2daily", "intraday60m2daily")
MODELS = ("lstm", "mlp", "xgboost")
SCHEMES = ("universal", "augmented")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


frames: dict[tuple[str, str, str], pl.DataFrame] = {}
inputs: dict[str, str] = {}
summary = []
for task in TASKS:
    for model in MODELS:
        for scheme in SCHEMES:
            run = ROOT / "experiments_fixed81_nextday" / f"task={task}" / f"model={model}" / f"scheme={scheme}"
            paths = [run / name for name in ("manifest.json", "validation.json", "predictions.parquet")]
            if not all(path.is_file() for path in paths):
                raise SystemExit(f"incomplete next-day nonlinear run: {run}")
            manifest = json.loads(paths[0].read_text())
            validation = json.loads(paths[1].read_text())
            if manifest.get("bounded") or validation.get("bounded") or validation.get("status") != "passed":
                raise SystemExit(f"unvalidated or bounded next-day nonlinear run: {run}")
            frame = add_losses(pl.read_parquet(paths[2]))
            frames[(task, model, scheme)] = frame
            inputs.update({str(path): digest(path) for path in paths})
            stocks = frame.group_by("ts_code").agg(pl.col("qlike", "log_mse").mean())
            summary.append(
                {
                    "task": task,
                    "model": model,
                    "scheme": scheme,
                    "rows": frame.height,
                    "stock_equal_qlike": float(stocks["qlike"].mean()),
                    "stock_equal_log_mse": float(stocks["log_mse"].mean()),
                }
            )

aligned_all, alignment = align_predictions(
    {f"{task}_{model}_{scheme}": frame for (task, model, scheme), frame in frames.items()},
    keys=["trade_date", "ts_code"],
)

OUTPUT.mkdir(parents=True, exist_ok=True)
dm = []
for task in TASKS:
    names = [f"{model}_{scheme}" for model in MODELS for scheme in SCHEMES]
    task_frames = {
        f"{model}_{scheme}": frames[(task, model, scheme)]
        for model in MODELS
        for scheme in SCHEMES
    }
    aligned, _ = align_predictions(task_frames, keys=["trade_date", "ts_code"])
    day = daily_losses(aligned, names)
    for left, right in combinations(names, 2):
        for metric in ("qlike", "log_mse"):
            metric_day = daily_losses(aligned, names, loss=metric)
            difference = metric_day[f"{left}__{metric}"].to_numpy() - metric_day[f"{right}__{metric}"].to_numpy()
            dm.append(
                {
                    "comparison": "within_task_candidates",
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
        day.select(qlike_columns).to_numpy(), names, size=0.05, reps=5000, block_size=5, seed=42
    )
    atomic_json(mcs, OUTPUT / f"mcs_{task}.json")
    atomic_parquet(day, OUTPUT / f"daily_losses_{task}.parquet")

for model in MODELS:
    for scheme in SCHEMES:
        for task in TASKS[1:]:
            pair, _ = align_predictions(
                {
                    "daily": frames[("daily2daily", model, scheme)],
                    "intraday": frames[(task, model, scheme)],
                },
                keys=["trade_date", "ts_code"],
            )
            for metric in ("qlike", "log_mse"):
                day = daily_losses(pair, ["daily", "intraday"], loss=metric)
                difference = day[f"daily__{metric}"].to_numpy() - day[f"intraday__{metric}"].to_numpy()
                dm.append(
                    {
                        "comparison": "intraday2daily_vs_daily2daily",
                        "task": task,
                        "model": model,
                        "scheme": scheme,
                        "metric": metric,
                        "difference": "daily2daily_minus_intraday2daily",
                        "positive_favors": "intraday2daily",
                        **dm_test(difference, bandwidth=5),
                    }
                )

table = pl.DataFrame(summary).sort(["task", "stock_equal_qlike"])
table.write_csv(OUTPUT / "summary.csv")
atomic_json(dm, OUTPUT / "dm_tests.json")
atomic_json(
    {
        "asset": "fixed81_nextday_nonlinear",
        "runs": len(summary),
        "alignment": alignment,
        "summary_weighting": "mean over OOS observations within stock, then equal stock weights",
        "dm": "daily stock-equal losses; Bartlett HAC bandwidth 5 days; two-sided unadjusted p-values",
        "mcs": "daily stock-equal QLIKE; range statistic; circular blocks of 5 days; 5000 draws; seed42; size 0.05",
        "scope": "current LSTM, MLP, and XGBoost Universal/Augmented candidates; MCS changes if candidates change",
        "inputs": inputs,
        "evaluator_hash": digest(Path("src/intraday_volatility/evaluation.py")),
        "script_hash": digest(Path(__file__)),
    },
    OUTPUT / "manifest.json",
)

lines = [
    "# Daily2Daily and Intraday2Daily nonlinear models",
    "",
    "All 24 fixed81 runs use the same 87,388 next-day daily-RV prediction keys. Each source run is unbounded and independently validated.",
    "",
    "| Input | Model | Scheme | Stock-equal QLIKE | Stock-equal log MSE |",
    "|---|---|---|---:|---:|",
]
for row in table.to_dicts():
    lines.append(
        f'| {row["task"]} | {row["model"]} | {row["scheme"]} | '
        f'{row["stock_equal_qlike"]:.6f} | {row["stock_equal_log_mse"]:.6f} |'
    )
lines.extend(
    [
        "",
        "`dm_tests.json` contains every within-task pair and each same-model intraday-versus-daily comparison for QLIKE and log MSE. The four MCS files apply only to the six nonlinear candidates reported for that task.",
        "",
        "LSTM and XGBoost are paper-appendix supplement implementations because the authors' public repository does not provide their training scripts. Neural runs use one seed (42); batch 4096 is an execution adaptation.",
    ]
)
(OUTPUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps({"output": str(OUTPUT), "runs": len(summary), "alignment": alignment}))
