"""Seed 42 only. Direct A2 tests are exploratory, separate from earlier families."""

from pathlib import Path
from zipfile import ZipFile
import numpy as np
import polars as pl
from slot_ols import setup, ld, WORK
from prepare import pd, read
from restore import CACHE
from intraday_volatility.postdefense_train import checked_predictions
from intraday_volatility.linkage_report import aggregate, compare
from report_industry_existing_robustness import holm_adjust

OUT = Path(__file__).resolve().parent
PINS = read(Path("configs/linkage_v2_baselines.json"))


def report(v, name):
    with ZipFile(CACHE / f"v{v}.zip") as f:
        return pl.read_csv(f.read("reports/" + name + ".csv"))


def path(h, arm, w):
    if h == 30:
        if arm in ("XS", "XU"):
            return WORK / "tree30" / f"{arm}{w}.parquet"
        if arm in ["MB", "LB", "MCplus", "MIK", "GB"]:
            return WORK / "linkage30" / arm / str(w) / "predictions.parquet"
    return CACHE / str(h) / arm / f"{w}.parquet"


def forecasts(h, arm, refs, audit):
    pool = 81 if arm in ("XS", "XU") else 69
    frames = []
    for w in range(5):
        file = path(h, arm, w)
        sha = pd.digest(file)
        pin = PINS.get(f"{h}-{arm}-{w}")
        if pin:
            assert pin["sha256"] == sha
        f = checked_predictions(pl.read_parquet(file), refs[w])
        audit.append(
            dict(
                h=h,
                arm=arm,
                w=w,
                n=f.height,
                file=str(file.relative_to(pd.PROJECT)),
                sha256=sha,
                baseline_pin=bool(pin),
            )
        )
        frames.append(f)
    item = aggregate(frames)
    ref = (
        report(2 if arm == "B" else 1, "summary")
        .filter((pl.col("horizon") == h) & (pl.col("arm") == arm))
        .row(0, named=True)
    )
    assert (
        len(item[1]) == pool
        and item[2].sum() == ref["rows"] == ld.CFG["expected_rows"][str(h)][str(pool)]
    )
    for m in ["qlike", "log_mse"]:
        np.testing.assert_allclose(
            (item[3][m].sum(0) / item[2].sum(0)).mean(), ref[m], atol=1e-11, rtol=0
        )
    np.testing.assert_allclose(
        item[4], [ref[f"w{w}_qlike"] for w in range(5)], atol=1e-11, rtol=0
    )
    return frames


def run():
    setup()
    audit = []
    for family, pairs in [
        ("A2", [("MB", "MR")]),
        ("A4", [("XS", "XU")]),
        ("B1", [("MCplus", "B"), ("B", "MIK"), ("MCplus", "MIK")]),
    ]:
        rows = []
        pool = 81 if family == "A4" else 69
        for h in (30, 60):
            refs = [ld.get_panel(h, w, pool).reference() for w in range(5)]
            frames = {
                n: forecasts(h, n, refs, audit)
                for n in sorted({a for pair in pairs for a in pair})
            }
            for first in [0, 1] if h == 30 and family != "A4" else [0]:
                v = {n: aggregate(f[first:]) for n, f in frames.items()}
                for a, b in pairs:
                    for row in compare(
                        v[a],
                        v[b],
                        dict(
                            horizon=h,
                            pool=pool,
                            baseline=a,
                            candidate=b,
                            first_window=first,
                            rows=int(v[a][2].sum()),
                        ),
                    ):
                        m = row["metric"]
                        for k, n in [("base_loss", a), ("new_loss", b)]:
                            row[k] = float((v[n][3][m].sum(0) / v[n][2].sum(0)).mean())
                        rows.append(row)
        for first in (0, 1):
            for block in (5, 1, 10):
                for metric in ("qlike", "log_mse"):
                    group = [
                        r
                        for r in rows
                        if r["first_window"] == first
                        and r["metric"] == metric
                        and r["block_days"] == block
                    ]
                    holm_adjust(group)
                    for r in group:
                        r["planned_family_size"] = len(group)
                        if first == 0 and family != "A2":
                            orig = report(
                                1 if family == "A4" else 2, "comparisons"
                            ).filter(
                                *[
                                    pl.col(k) == r[k]
                                    for k in (
                                        "horizon",
                                        "baseline",
                                        "candidate",
                                        "metric",
                                        "block_days",
                                    )
                                ]
                            )
                            assert orig.height == 1
                            for k in [
                                "improvement",
                                "ci_low",
                                "ci_high",
                                "p_raw",
                                "stocks_won",
                                "qlike_windows_won",
                                "relative_pct",
                            ] + (
                                ["p_holm"] if block == 5 and metric == "qlike" else []
                            ):
                                assert abs(orig[k].item() - r[k]) < 1e-9, (k, r)
                both = [
                    dict(r)
                    for r in rows
                    if r["first_window"] == first and r["block_days"] == block
                ]
                holm_adjust(both)
                for r, s in zip(
                    [
                        r
                        for r in rows
                        if r["first_window"] == first and r["block_days"] == block
                    ],
                    both,
                ):
                    r["holm_across_both_metrics"] = s["p_holm"]
        pl.DataFrame(rows).write_csv(OUT / f"{family}_paired.csv")
        print(
            family,
            [
                (r["horizon"], r["metric"], r["relative_pct"], r["p_holm"])
                for r in rows
                if r["block_days"] == 5 and not r["first_window"]
            ],
            flush=True,
        )
    pl.DataFrame(audit).write_csv(OUT / "paired_inventory.csv")
    report(2, "decomposition").write_csv(OUT / "B1_decomposition.csv")


if __name__ == "__main__":
    run()
