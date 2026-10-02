"""Collect the frozen paper-table result cells into a reviewable CSV.

This script reads existing, already evaluated tables. It never retrains or
re-scores models, and it keeps the original per-table metrics unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import polars as pl


TABLES = (
    ("Table 3", "table_03_out_of_sample_performance.csv", "Frequency", 61),
    ("Table 4 pilot", "table_04_unseen_stock_performance.csv", None, 8),
    ("Table 5", "table_05_intraday2daily.csv", "Predictor frequency", 45),
    ("Table 6 and ARIMA", "table_06_robustness.csv", "Input", 25),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path,
                        default=Path("artifacts/research_v3_author/paper_results_detailed/tables"))
    parser.add_argument("--output", type=Path,
                        default=Path("docs/thesis/已完成模型实验单元_2026-10-01.csv"))
    args = parser.parse_args()
    artifact_root = args.tables.parent
    author_root = artifact_root.parent
    primary_inputs = {
        horizon: json.loads((author_root / f"reports_current/horizon={horizon}/manifest.json")
                            .read_text())["input_hashes"]
        for horizon in (10, 30, 60)
    }
    unseen_counts = {
        item["model"]: item["len"]
        for item in (pl.scan_parquet(author_root / "table4_unseen_2021_expanded_60m/predictions.parquet")
                     .group_by("model").len().collect().to_dicts())
    }
    rows: list[dict[str, str | int]] = []
    for paper_table, name, input_column, expected in TABLES:
        source = args.tables / name
        with source.open(newline="") as handle:
            source_rows = list(csv.DictReader(handle))
        if len(source_rows) != expected:
            raise ValueError(f"{source}: expected {expected} rows, found {len(source_rows)}")
        for index, row in enumerate(source_rows, start=1):
            model, scheme = row["Model"], row["Scheme"]
            mapping = ("A股局部试产；非原论文Table 4完整复现" if paper_table == "Table 4 pilot"
                       else "A股新增ARIMA基准" if paper_table == "Table 6 and ARIMA" and model == "SARIMA"
                       else "原论文实验结构的A股适配")
            if paper_table == "Table 4 pilot":
                prediction = author_root / "table4_unseen_2021_expanded_60m/predictions.parquet"
                report = author_root / "table4_unseen_2021_expanded_60m/REPORT.md"
                input_family = author_root / "table4_unseen_2021_expanded_60m/observations"
            elif paper_table == "Table 3" and row[input_column] != "1-day":
                horizon = int(row[input_column].removesuffix("-min"))
                token = f"/model={model.lower()}/scheme={scheme.lower()}/"
                choices = [Path(path) for path in primary_inputs[horizon]
                           if token in path and path.endswith("/predictions.parquet")]
                if len(choices) != 1:
                    raise ValueError(f"expected one frozen prediction for {model} {scheme} {horizon}m, got {choices}")
                prediction = choices[0]
                report = author_root / f"reports_current/horizon={horizon}/REPORT.md"
                input_family = author_root / f"observations_fixed81_zero_flags/horizon={horizon}"
            else:
                task = ("daily2daily" if paper_table in ("Table 3", "Table 6 and ARIMA")
                        and row[input_column] in ("1-day", "Traditional daily")
                        else f"intraday{row[input_column].removesuffix('-min')}m2daily")
                prediction = (author_root / "experiments_fixed81_nextday" / f"task={task}" /
                              f"model={model.lower()}" / f"scheme={scheme.lower()}" / "predictions.parquet")
                report_name = ("intraday2daily_full" if paper_table == "Table 5"
                               else "nextday_robustness" if paper_table == "Table 6 and ARIMA"
                               else "nextday_nonlinear")
                report = author_root / "reports_current" / report_name / "REPORT.md"
                input_family = (author_root /
                                ("nextday_robust_fixed81" if paper_table == "Table 6 and ARIMA"
                                 and model in ("SHAR", "HARQ") else "nextday_fixed81") /
                                f"task={task}")
            manifest = (author_root / "table4_unseen_2021_expanded_60m/manifest.json"
                        if paper_table == "Table 4 pilot" else prediction.parent / "manifest.json")
            for required in (input_family, prediction, manifest, report):
                if not required.exists():
                    raise FileNotFoundError(required)
            rows.append({
                "experiment_id": f"{paper_table.replace(' ', '_').upper()}_{index:03d}",
                "paper_section": paper_table,
                "paper_mapping": mapping,
                "model": model,
                "scheme": scheme,
                "input_or_frequency": row[input_column] if input_column else "60-min unseen stock",
                "stocks": row.get("Stocks", "81"),
                "prediction_rows": (unseen_counts[f"{model.lower()}_" +
                                                  ("unseen" if scheme == "Unseen-stock baseline"
                                                   else scheme.lower())]
                                    if paper_table == "Table 4 pilot" else row["Rows"]),
                "log_mse": row["log MSE"],
                "qlike": row["QLIKE"],
                "ru_percent": row["RU (%)"],
                "input_family": str(input_family),
                "prediction_file": str(prediction),
                "prediction_model_filter": (f"{model.lower()}_" +
                                            ("unseen" if scheme == "Unseen-stock baseline"
                                             else scheme.lower())
                                            if paper_table == "Table 4 pilot" else ""),
                "run_manifest": str(manifest),
                "review_report": str(report),
                "source_csv": str(source),
            })
    keys = [(r["paper_section"], r["model"], r["scheme"], r["input_or_frequency"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate experiment cells in source tables")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} reviewed result cells to {args.output}")


if __name__ == "__main__":
    main()
