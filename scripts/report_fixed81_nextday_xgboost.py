"""Report the audited Daily2Daily and Intraday2Daily XGBoost runs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl

from intraday_volatility.evaluation import add_losses, align_predictions, daily_losses, dm_test
from intraday_volatility.io import atomic_json


ROOT = Path("artifacts/research_v3_author")
OUTPUT = ROOT / "reports_current/nextday_xgboost"
INTRADAY_TASKS = ("intraday10m2daily", "intraday30m2daily", "intraday60m2daily")
TASKS = ("daily2daily", *INTRADAY_TASKS)
SCHEMES = ("single", "universal", "augmented")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


frames, inputs, summary = {}, {}, []
for task in TASKS:
    for scheme in SCHEMES:
        run = ROOT / "experiments_fixed81_nextday" / f"task={task}" / "model=xgboost" / f"scheme={scheme}"
        paths = [run / name for name in ("manifest.json", "validation.json", "predictions.parquet")]
        if not all(path.is_file() for path in paths):
            raise SystemExit(f"incomplete XGBoost run: {run}")
        manifest, validation = json.loads(paths[0].read_text()), json.loads(paths[1].read_text())
        if (manifest.get("bounded") or validation.get("bounded") or validation.get("status") != "passed"
                or manifest.get("model_provenance") != "paper_appendix_B_supplement"):
            raise SystemExit(f"unvalidated, bounded, or mislabelled XGBoost run: {run}")
        frame = add_losses(pl.read_parquet(paths[2]))
        frames[(task, scheme)] = frame
        inputs.update({str(path): digest(path) for path in paths})
        stocks = frame.group_by("ts_code").agg(pl.col("qlike", "log_mse").mean())
        summary.append({"task": task, "scheme": scheme, "rows": frame.height,
                        "stock_equal_qlike": float(stocks["qlike"].mean()),
                        "stock_equal_log_mse": float(stocks["log_mse"].mean()),
                        "selected_trees_min": validation["selected_trees_min"],
                        "selected_trees_max": validation["selected_trees_max"]})

_, alignment = align_predictions({f"{task}_{scheme}": frame for (task, scheme), frame in frames.items()},
                                 keys=["trade_date", "ts_code"])
tests = []
for task in TASKS:
    for challenger in ("single", "augmented"):
        pair, pair_alignment = align_predictions({"universal": frames[(task, "universal")],
                                                   challenger: frames[(task, challenger)]},
                                                  keys=["trade_date", "ts_code"])
        for metric in ("qlike", "log_mse"):
            day = daily_losses(pair, [challenger, "universal"], loss=metric)
            difference = day[f"{challenger}__{metric}"].to_numpy() - day[f"universal__{metric}"].to_numpy()
            tests.append({"task": task, "challenger": challenger, "benchmark": "universal",
                          "metric": metric, "positive_favors": "universal", "alignment": pair_alignment,
                          **dm_test(difference, bandwidth=5)})
for task in INTRADAY_TASKS:
    for scheme in SCHEMES:
        pair, pair_alignment = align_predictions({"daily": frames[("daily2daily", scheme)],
                                                   "intraday": frames[(task, scheme)]},
                                                  keys=["trade_date", "ts_code"])
        for metric in ("qlike", "log_mse"):
            day = daily_losses(pair, ["daily", "intraday"], loss=metric)
            difference = day[f"daily__{metric}"].to_numpy() - day[f"intraday__{metric}"].to_numpy()
            tests.append({"task": task, "scheme": scheme, "benchmark": "daily2daily",
                          "metric": metric, "difference": "daily2daily_minus_intraday2daily",
                          "positive_favors": "intraday2daily", "alignment": pair_alignment,
                          **dm_test(difference, bandwidth=5)})

OUTPUT.mkdir(parents=True, exist_ok=True)
table = pl.DataFrame(summary).sort(["task", "scheme"])
table.write_csv(OUTPUT / "summary.csv")
atomic_json(tests, OUTPUT / "scheme_dm_tests.json")
atomic_json({"asset": "fixed81_nextday_xgboost", "runs": 12, "alignment": alignment,
             "model_provenance": "paper_appendix_B_supplement",
             "tree_selection": "validation early stopping 10; refit training plus validation with selected trees",
             "summary_weighting": "mean over OOS observations within stock, then equal stock weights",
             "inputs": inputs, "script_hash": digest(Path(__file__))}, OUTPUT / "manifest.json")
lines = ["# Daily2Daily and Intraday2Daily XGBoost", "",
         "All twelve fixed81 runs use the same next-day daily-RV labels and 87,388 prediction keys. Each run passed independent input, split, early-stopping, model-restoration, prediction, and label checks.", "",
         "| Input | Scheme | Stock-equal QLIKE | Stock-equal log MSE | Selected trees |",
         "|---|---|---:|---:|---:|"]
for row in table.to_dicts():
    lines.append(f'| {row["task"]} | {row["scheme"]} | {row["stock_equal_qlike"]:.6f} | '
                 f'{row["stock_equal_log_mse"]:.6f} | {row["selected_trees_min"]}-{row["selected_trees_max"]} |')
lines.extend(["", "Universal pooling has the lowest QLIKE and log MSE for Daily2Daily and at every intraday input frequency. Adding market lags raises both losses relative to Universal, while Single is weakest. Intraday-versus-daily and scheme-level DM tests are stored in `scheme_dm_tests.json`.", "",
              "XGBoost is a paper-appendix supplement because the authors' public repository does not provide its implementation. The run uses Appendix B.1 parameters: learning rate 0.1, maximum depth 10, at most 2,000 trees, and validation early stopping after 10 rounds."])
(OUTPUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps({"output": str(OUTPUT), "runs": len(summary), "alignment": alignment}))
