"""Read archived predictions without restoring them. Run from project root."""

import csv
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import polars as pl

from report_industry_existing_robustness import (
    checked_predictions,
    loss_matrices,
    bootstrap_statistics,
    inference,
    holm_adjust,
)
from report_fixed81_sample_heterogeneity import build_bootstrap_weights

here = Path(__file__).resolve().parent
paths = {
    30: Path("output/行业核心实验/现有预测稳健性复核"),
    60: Path("output/60分钟行业扩展/全量结果"),
}


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def archived_predictions(horizon, reports):
    prefix = (
        "industry_core_frozen_v1" if horizon == 30 else "industry_core_60m_frozen_v1"
    )
    archive = Path("artifacts/_archives_20261027") / (
        "research_v3_author__" + prefix + ".tar.zst"
    )
    targets = {
        f"research_v3_author/{prefix}/runs/task={horizon}m/model={model}/scheme={scheme}/seed=42/predictions.parquet": (
            model,
            scheme,
        )
        for model in ("ols", "lstm")
        for scheme in ("B", "D")
    }
    fingerprints = {
        r["path"].split("/artifacts/")[-1]: r["sha256"]
        for r in read_csv(reports / "input_hashes.csv")
        if r["kind"] == "aggregate_prediction"
    }
    assert targets.keys() <= fingerprints.keys()
    result, ref = {}, None
    with subprocess.Popen(
        ["zstd", "-dc", str(archive)], stdout=subprocess.PIPE
    ) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=1024**2) as stream:
            for member in stream:
                if member.name not in targets:
                    continue
                raw = stream.extractfile(member).read()
                assert hashlib.sha256(raw).hexdigest() == fingerprints[member.name]
                key = targets.pop(member.name)
                frame = checked_predictions(pl.read_parquet(io.BytesIO(raw)), ref)
                if ref is None:
                    ref = frame
                result[key] = frame["qlike"]
        while proc.stdout.read(1024**2):
            pass
        assert proc.wait() == 0 and not targets
    return ref.select("trade_date", "ts_code").with_columns(
        (result[m, "B"] - result[m, "D"]).alias(m) for m in ("ols", "lstm")
    )


rows = []
for h, path in paths.items():
    print("Reading", h, flush=True)
    f = archived_predictions(h, path)
    dates, stocks, counts, sums = loss_matrices(f, ["ols", "lstm"])
    assert len(stocks) == 69 and f.height == {30: 592783, 60: 296482}[h]
    labels = {
        r["ts_code"]: r["industry"] for r in read_csv(path / "stock_improvements.csv")
    }
    keep = np.array([labels[s] not in ("通信设备", "元器件") for s in stocks])
    assert keep.sum() == 52
    paired = read_csv(path / "paired_comparisons.csv")
    for block in (5, 1, 10):
        weights = build_bootstrap_weights(dates, block, 5000, 42)
        stats = {}
        for model in ("ols", "lstm"):
            point, dist = bootstrap_statistics(sums[model], counts, weights)
            stats[model] = (point, dist)
            old = next(
                r
                for r in paired
                if r["metric"] == "qlike"
                and int(r["block_days"]) == block
                and r["comparison"] == f"{h}m_{model}_B_D_s42"
            )
            for k, v in inference(point.mean(), dist.mean(axis=1)).items():
                assert abs(v - float(old[k])) < 1e-10
        op, od = stats["ols"]
        lp, ld = stats["lstm"]
        for name, p, d in [
            ("OLS_minus_LSTM", op - lp, od - ld),
            ("OLS_exclude_two_sectors", op[keep], od[:, keep]),
        ]:
            rows.append(
                dict(
                    horizon=h,
                    comparison=name,
                    block_days=block,
                    stocks=len(p),
                    dates=len(dates),
                    **inference(p.mean(), d.mean(axis=1)),
                    p_holm=None,
                )
            )
holm_adjust(
    [r for r in rows if r["comparison"] == "OLS_minus_LSTM" and r["block_days"] == 5]
)
with (here / "paired_diagnostics.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    # Keep 12 decimals in the CSV to suppress rounding noise in parallel sums.
    for row in rows:
        writer.writerow(
            {k: round(v, 12) if isinstance(v, float) else v for k, v in row.items()}
        )
print(*rows, sep="\n")
