"""Cross-check paired summaries, family scope, and exposure-change calculations."""

from pathlib import Path
import hashlib
import polars as pl
from paired import report, OUT, CACHE, holm_adjust
from intraday_volatility.io import atomic_json


def csv(name):
    return pl.read_csv(OUT / (name + ".csv"))


def five(name):
    return csv(name + "_paired").filter(
        (pl.col("block_days") == 5) & (pl.col("first_window") == 0)
    )


stats = csv("A1_stats")
assert stats.height == 24 and csv("A1_members").height == 97
assert csv("A1_coverage").height == 97 * 4
for p, n in [(81, 170181), (69, 144969), (16, 20898)]:
    for r in stats.filter(pl.col("pool") == p).to_dicts():
        assert r["n"] == n * 240 // r["h"] and r["p05"] <= r["median"] <= r["p95"]
extra = five("A2").filter(pl.col("metric") == "qlike").to_dicts()
tests = (
    report(1, "comparisons")
    .filter(
        (pl.col("block_days") == 5)
        & (pl.col("metric") == "qlike")
        & (pl.col("family") == "signal")
    )
    .to_dicts()
)
assert len(tests) == 16
for r in extra:
    r.update(family="signal_extended", seed=42)
rows = tests + extra
holm_adjust(rows)
pl.DataFrame(
    [
        {k: r[k] for k in ["horizon", "baseline", "candidate", "p_raw", "p_holm"]}
        for r in rows
    ]
).write_csv(OUT / "A2_extended_18.csv")
print("wide family", [(r["horizon"], r["p_holm"]) for r in extra])
base = pl.read_csv("output/论文图表_20261217/inputs/base_tests.csv").filter(
    (pl.col("baseline") == "xgboost_single")
    & (pl.col("candidate") == "xgboost_universal")
)
t = []
for r in five("A4").to_dicts():
    old = base.filter(
        (pl.col("minutes") == r["horizon"]) & (pl.col("metric") == r["metric"])
    ).row(0, named=True)
    assert old["observations"] == r["rows"]
    for label, x in [("原固定配置", old), ("验证选深度", r)]:
        t.append(
            dict(
                minutes=r["horizon"],
                protocol=label,
                metric=x["metric"],
                n=r["rows"],
                single=x["base_loss"],
                pooled=x.get("candidate_loss", x.get("new_loss")),
                gain_pct=x.get("percent_gain", x.get("relative_pct")),
                ci_low=x["ci_low"],
                ci_high=x["ci_high"],
                wins=x["stocks_won"],
                p_holm=x["p_holm"],
            )
        )
pl.DataFrame(t).write_csv(OUT / "T37_extended.csv")
assert len(t) == 8
tests = csv("A3_paired")
summary = csv("A3_summary")
assert summary.height == 33 and tests.height == 36
for r in tests.to_dicts():

    def get(model):
        v = summary.filter(
            (pl.col("pool") == r["pool"])
            & (pl.col("h") == r["h"])
            & (pl.col("model") == model)
        )
        assert v.height == 1
        return v["RU" if r["bps"] == 0 else "RU_" + str(r["bps"]) + "bp"].item()

    assert abs(get(r["new"]) - get(r["base"]) - r["improvement"]) < 1e-10
for r in summary.to_dicts():
    assert r["RU"] <= 4 and r["RU_10bp"] < r["RU_5bp"] < r["RU"]
    assert abs(r["RU"] - 0.1 * r["annual_turnover"] - r["RU_10bp"]) < 1e-9
    if r["pool"] == 81:
        m, s, q = r["model"].split("_")
        ref = pl.read_csv("output/论文图表_20261217/data/T29.csv").filter(
            (pl.col("model") == m) & (pl.col("scheme") == s)
        )
        assert abs(ref[q + "2daily"].item() - r["qlike"]) < 1e-10
for r in csv("B1_decomposition").to_dicts():
    assert abs(r["pool_pct"] + r["inputs_pct"] - r["total_pct"]) < 1e-10
for r in csv("drive_inventory").to_dicts():
    assert (CACHE / r["path"]).stat().st_size == r["size"]
files = {
    r["file"]: r["sha256"]
    for n in ("paired_inventory", "A3_inventory")
    for r in csv(n).to_dicts()
}
assert len(files) == 110
for k, v in files.items():
    assert hashlib.sha256(Path(k).read_bytes()).hexdigest() == v
atomic_json(
    dict(
        status="passed",
        prediction_files=len(files),
        A1_stats=stats.height,
        A2_main=five("A2").height,
        A3_models=summary.height,
        A3_tests=tests.height,
        A4_main=five("A4").height,
        B1_main=five("B1").height,
        report_hashes={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in CACHE.glob("v*.zip")
        },
        csv_hashes={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(OUT.glob("*.csv"))
        },
    ),
    OUT / "validation.json",
)
