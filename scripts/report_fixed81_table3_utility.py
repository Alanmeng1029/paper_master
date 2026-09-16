"""Build Table 3 no-transaction-cost realized utility for completed runs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from intraday_volatility.io import atomic_json, atomic_parquet


ROOT = Path("artifacts/research_v3_author")
OUTPUT = ROOT / "reports_current/table3_utility"
DAILY_SCHEMES = {
    "sarima": ("single",),
    "har": ("single", "universal", "augmented"),
    "ols": ("single", "universal", "augmented"),
    "lasso": ("single", "universal"),
    "xgboost": ("single", "universal", "augmented"),
    "mlp": ("universal", "augmented"),
    "lstm": ("universal", "augmented"),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def realized_utility(frame: pl.DataFrame, sharpe_ratio: float = 0.4, gamma: float = 2.0) -> np.ndarray:
    error = frame["target_log_rv"].to_numpy() - frame["prediction_log_rv"].to_numpy()
    with np.errstate(over="raise", invalid="raise"):
        result = 100.0 * (
            sharpe_ratio**2 / gamma * np.exp(error / 2.0)
            - sharpe_ratio**2 / (2.0 * gamma) * np.exp(error)
        )
    if not np.isfinite(result).all():
        raise ValueError("nonfinite Table 3 realized utility")
    return result


def summarize(frame: pl.DataFrame) -> dict:
    values = realized_utility(frame)
    stocks = frame.select("ts_code").with_columns(pl.Series("ru_percent", values)).group_by("ts_code").mean()
    return {
        "rows": frame.height,
        "stocks": stocks.height,
        "stock_equal_ru_percent": float(stocks["ru_percent"].mean()),
    }


def main() -> None:
    perfect = pl.DataFrame({"target_log_rv": [0.0], "prediction_log_rv": [0.0]})
    if not np.isclose(realized_utility(perfect)[0], 4.0, rtol=0.0, atol=1e-15):
        raise AssertionError("perfect-forecast RU anchor must equal 4 percent")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    inputs = {}
    rows = []

    for horizon in (10, 30, 60):
        report = ROOT / "reports_current" / f"horizon={horizon}"
        manifest = json.loads((report / "manifest.json").read_text())
        for path in (report / "summary.json", report / "manifest.json"):
            inputs[str(path)] = digest(path)
        for row in json.loads((report / "summary.json").read_text()):
            rows.append(
                {
                    "frequency": f"{horizon}m",
                    "candidate": row["candidate"],
                    "rows": manifest["alignment"]["common_rows"],
                    "stocks": 81,
                    "stock_equal_ru_percent": row["ru_percent"],
                }
            )

    daily_root = ROOT / "experiments_fixed81_nextday/task=daily2daily"
    for model, schemes in DAILY_SCHEMES.items():
        for scheme in schemes:
            run = daily_root / f"model={model}" / f"scheme={scheme}"
            paths = [run / name for name in ("manifest.json", "validation.json", "predictions.parquet")]
            if not all(path.is_file() for path in paths):
                raise SystemExit(f"incomplete Daily2Daily Table 3 run: {run}")
            validation = json.loads(paths[1].read_text())
            if validation.get("status") != "passed" or validation.get("bounded"):
                raise SystemExit(f"unvalidated Daily2Daily Table 3 run: {run}")
            result = summarize(pl.read_parquet(paths[2]))
            if result["rows"] != validation["rows"] or result["stocks"] != 81:
                raise ValueError(f"Daily2Daily validation inventory differs: {run}")
            rows.append({"frequency": "1d", "candidate": f"{model}_{scheme}", **result})
            inputs.update({str(path): digest(path) for path in paths})

    frame = pl.DataFrame(rows).sort("frequency", "stock_equal_ru_percent", descending=[False, True])
    atomic_parquet(frame, OUTPUT / "summary.parquet")
    atomic_json(
        {
            "status": "produced",
            "completed_cells": frame.height,
            "expected_table3_cells": 68,
            "perfect_forecast_ru_percent": 4.0,
            "equation": "paper Equation 21",
            "sharpe_ratio": 0.4,
            "gamma": 2.0,
            "weighting": "mean within stock then equal stock weights",
            "transaction_costs": False,
            "inputs": inputs,
        },
        OUTPUT / "manifest.json",
    )
    lines = [
        "# Table 3 no-transaction-cost realized utility",
        "",
        f"Completed and validated statistical-loss runs covered: {frame.height}/68.",
        "RU follows Equation (21), SR=0.4 and gamma=2; the perfect-forecast anchor is 4%.",
        "",
        "| Frequency | Candidate | Rows | RU (%) |",
        "|---|---|---:|---:|",
    ]
    lines.extend(
        f"| {row['frequency']} | {row['candidate']} | {row['rows']} | {row['stock_equal_ru_percent']:.6f} |"
        for row in frame.iter_rows(named=True)
    )
    lines.extend(["", "RU-TC is not produced because bid/ask spread data are unavailable."])
    (OUTPUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"output": str(OUTPUT), "completed_cells": frame.height}))


if __name__ == "__main__":
    main()
