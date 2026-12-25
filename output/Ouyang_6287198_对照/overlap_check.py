"""Score local frozen forecasts on names and test dates shared with the paper.
This does not reconstruct the paper's training or prediction keys."""

from pathlib import Path
from datetime import date
import json, hashlib, subprocess, tarfile, io
import polars as pl
import numpy as np
from intraday_volatility.evaluation import add_losses
from report_fixed81_sample_heterogeneity import KEYS, build_bootstrap_weights
from report_industry_existing_robustness import (
    bootstrap_statistics,
    inference,
    loss_matrices,
)

out = Path(__file__).resolve().parent
root = Path("artifacts/research_v3_author/reports_current")
stocks = pl.read_csv(out / "paper_stocks.csv")["ts_code"].to_list()
refs = {}
expected = {}
for h in (30, 60):
    rep = root / f"horizon={h}"
    for r in json.loads((rep / "summary.json").read_text()):
        expected[h, r["candidate"]] = r["qlike"]
    for p, sha in json.loads((rep / "manifest.json").read_text())[
        "input_hashes"
    ].items():
        for m in (
            "lstm_universal",
            "lstm_augmented",
            "xgboost_single",
            "xgboost_universal",
        ):
            model, scheme = m.split("_")
            if f"model={model}/scheme={scheme}/" in p and p.endswith(
                "/predictions.parquet"
            ):
                refs[p.removeprefix("artifacts/")] = (h, m, sha)
ir = root / "industry_lstm_30m"
for p, sha in json.loads((ir / "manifest.json").read_text())["input_hashes"].items():
    if "experiments_fixed81_industry_lstm/" in p and p.endswith("predictions.parquet"):
        refs[p.removeprefix("artifacts/")] = (30, "industry", sha)
assert len(refs) == 9
cols = KEYS + ["target_trade_date", "target_log_rv", "window"]
frames = {}
for group in ("experiments_fixed81", "experiments_fixed81_industry_lstm"):
    archive = (
        Path("artifacts/_archives_20261027") / f"research_v3_author__{group}.tar.zst"
    )
    with subprocess.Popen(
        ["zstd", "-dc", str(archive)], stdout=subprocess.PIPE
    ) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=1024**2) as stream:
            for entry in stream:
                if entry.name not in refs:
                    continue
                h, name, sha = refs.pop(entry.name)
                raw = stream.extractfile(entry).read()
                assert hashlib.sha256(raw).hexdigest() == sha
                f = pl.read_parquet(
                    io.BytesIO(raw), columns=cols + ["prediction_log_rv"]
                ).sort(KEYS)
                assert (
                    not f.null_count().sum_horizontal().item()
                    and f.select(KEYS).n_unique() == f.height
                )
                f = add_losses(f)
                if name == "industry":
                    industry = f
                    continue
                if h not in frames:
                    frames[h] = f.select(cols)
                assert f.select(cols).equals(frames[h].select(cols))
                frames[h] = frames[h].with_columns(f["qlike"].alias(name))
                assert (
                    abs(
                        f.group_by("ts_code")
                        .agg(pl.col("qlike").mean())["qlike"]
                        .mean()
                        - expected[h, name]
                    )
                    < 1e-10
                )
        while proc.stdout.read(1024**2):
            pass
        assert proc.wait() == 0
assert not refs
industry_codes = industry["ts_code"].unique().to_list()
restricted = frames[30].filter(pl.col("ts_code").is_in(industry_codes))
assert restricted.height == 592783 and restricted.select(cols).equals(
    industry.select(cols)
)
restricted = restricted.with_columns(industry["qlike"].alias("industry"))
for r in json.loads((ir / "summary.json").read_text()):
    if "lstm" in r["candidate"]:
        col = "industry" if r["candidate"].startswith("industry") else "lstm_augmented"
        assert (
            abs(
                restricted.group_by("ts_code").agg(pl.col(col).mean())[col].mean()
                - r["stock_equal_qlike"]
            )
            < 1e-10
        )
rows = []


def compare(f, h, pairs):
    for same_names, cut_time in (
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ):
        s = f.filter(pl.col("ts_code").is_in(stocks)) if same_names else f
        if cut_time:
            s = s.filter(
                (pl.col("trade_date") >= date(2020, 1, 1))
                & (pl.col("target_trade_date") <= date(2024, 12, 31))
            )
        dates, codes, n, v = loss_matrices(
            s, sorted({x for pair in pairs for x in pair})
        )
        w = build_bootstrap_weights(dates, 5, 5000, 42)
        for a, b in pairs:
            diff, draws = bootstrap_statistics(v[a] - v[b], n, w)
            x, y = [np.mean(v[m].sum(axis=0) / n.sum(axis=0)) for m in [a, b]]
            rows.append(
                dict(
                    minutes=h,
                    baseline=a,
                    candidate=b,
                    common_names=same_names,
                    common_period=cut_time,
                    stocks=len(codes),
                    rows=s.height,
                    first_origin=dates[0],
                    last_target=s["target_trade_date"].max(),
                    baseline_loss=x,
                    candidate_loss=y,
                    percent_gain=100 * (1 - y / x),
                    wins=int((diff > 0).sum()),
                    **inference(diff.mean(), draws.mean(axis=1)),
                )
            )


for h in (30, 60):
    compare(
        frames[h],
        h,
        [("xgboost_single", "xgboost_universal"), ("lstm_universal", "lstm_augmented")],
    )
compare(restricted, 30, [("lstm_augmented", "industry")])
pl.DataFrame(rows).write_csv(out / "local_overlap.csv", float_precision=9)
