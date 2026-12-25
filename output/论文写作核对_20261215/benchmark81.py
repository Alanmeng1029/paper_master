"""Exploratory re-scoring of frozen forecasts. Run from project root with PYTHONPATH=src:scripts."""

import hashlib, io, json, subprocess, tarfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import polars as pl
from intraday_volatility.evaluation import add_losses
from report_fixed81_sample_heterogeneity import KEYS, build_bootstrap_weights
from report_industry_existing_robustness import (
    bootstrap_statistics,
    holm_adjust,
    inference,
    loss_matrices,
)

root = Path("artifacts/research_v3_author/reports_current")
out = Path(__file__).resolve().parent
pairs = [
    ("lstm_universal", "lstm_augmented"),
    ("xgboost_single", "xgboost_universal"),
    ("xgboost_universal", "xgboost_augmented"),
    ("xgboost_universal", "lstm_augmented"),
    ("mlp_universal", "lstm_augmented"),
    ("mlp_universal", "mlp_augmented"),
]
targets = defaultdict(dict)
summary = {}
by_h = {}
for h in (10, 30, 60):
    path = root / f"horizon={h}"
    summary[h] = {
        r["candidate"]: r for r in json.loads((path / "summary.json").read_text())
    }
    by_h[h] = pairs[:1] if h == 10 else pairs
    for name in sorted({s for pair in by_h[h] for s in pair}):
        model, scheme = name.split("_")
        files = json.loads((path / "manifest.json").read_text())["input_hashes"]
        (p,) = [
            s
            for s in files
            if f"model={model}/scheme={scheme}/" in s
            and s.endswith("/predictions.parquet")
        ]
        targets[p.split("/")[2]][p.removeprefix("artifacts/")] = (h, name, files[p])

ref = {}
cols = KEYS + ["target_trade_date", "target_log_rv", "window"]
for group, wanted in targets.items():
    archive = (
        Path("artifacts/_archives_20261027") / f"research_v3_author__{group}.tar.zst"
    )
    with subprocess.Popen(
        ["zstd", "-dc", str(archive)], stdout=subprocess.PIPE
    ) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=1024**2) as stream:
            for entry in stream:
                if entry.name not in wanted:
                    continue
                h, name, sha = wanted.pop(entry.name)
                raw = stream.extractfile(entry).read()
                assert hashlib.sha256(raw).hexdigest() == sha
                f = pl.read_parquet(
                    io.BytesIO(raw), columns=cols + ["prediction_log_rv"]
                ).sort(KEYS)
                assert (
                    f.height == summary[h][name]["n"]
                    and not f.null_count().sum_horizontal().item()
                )
                if h not in ref:
                    assert f.select(KEYS).n_unique() == f.height
                    ref[h] = f.select(cols)
                assert ref[h].select(cols).equals(f.select(cols))
                f = add_losses(f)
                ref[h] = ref[h].with_columns(
                    f[m].alias(name + m) for m in ("qlike", "log_mse")
                )
                del f, raw
        while proc.stdout.read(1024**2):
            pass
        assert proc.wait() == 0 and not wanted
rows = []
for h, frame in sorted(ref.items()):
    dates, stocks, n, v = loss_matrices(
        frame, [s for s in frame.columns if s not in cols]
    )
    assert len(stocks) == 81
    w = build_bootstrap_weights(dates, 5, 5000, 42)
    for a, b in by_h[h]:
        for metric in ("qlike", "log_mse"):
            for name in (a, b):
                avg = np.mean(v[name + metric].sum(axis=0) / n.sum(axis=0))
                assert abs(avg - summary[h][name][metric]) < 1e-10
            stock, draws = bootstrap_statistics(v[a + metric] - v[b + metric], n, w)
            wins = (
                frame.select(
                    "ts_code",
                    "window",
                    (pl.col(a + metric) - pl.col(b + metric)).alias("gain"),
                )
                .group_by("window", "ts_code")
                .agg(pl.col("gain").mean())
                .group_by("window")
                .agg(pl.col("gain").mean(), pl.len())
            )
            assert wins.height == 5 and wins["len"].min() == 81
            rows.append(
                dict(
                    minutes=h,
                    baseline=a,
                    candidate=b,
                    metric=metric,
                    observations=frame.height,
                    base_loss=summary[h][a][metric],
                    candidate_loss=summary[h][b][metric],
                    percent_gain=100 * stock.mean() / summary[h][a][metric],
                    stocks_won=int((stock > 0).sum()),
                    windows_won=int((wins["gain"] > 0).sum()),
                    **inference(stock.mean(), draws.mean(axis=1)),
                    p_holm=None,
                )
            )
for metric in ("qlike", "log_mse"):
    holm_adjust([r for r in rows if r["metric"] == metric])
pl.DataFrame(rows).write_csv(out / "benchmark81.csv", float_precision=10)
