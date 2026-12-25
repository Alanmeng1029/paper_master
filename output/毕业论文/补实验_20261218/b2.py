"""Extra seed runs isolated from v1/v2. Source is embedded into the Colab notebook."""

import sys
import fcntl
from pathlib import Path
import numpy as np
import polars as pl
import torch
from intraday_volatility import linkage_v2 as v
from intraday_volatility.linkage_run import run_arm
from intraday_volatility.linkage_neural import fit
from intraday_volatility.linkage_report import aggregate, compare, load_new
from intraday_volatility.io import atomic_json
from report_industry_existing_robustness import holm_adjust


def compute(base, include_sector, pins, device):
    old, prev, root = (base / n for n in ["linkage_v1", "linkage_v2", "linkage_b2"])
    valid = v.read(prev / "reports/validation.json")
    fp = v.read(prev / "freeze.json")["fingerprint"]
    if (
        valid["status"] != "passed"
        or valid["new_fits"] != 160
        or valid["fingerprint"] != fp
    ):
        raise ValueError("请先完成 linkage_v2 的 all 模式")
    root.mkdir(exist_ok=True)
    names = ["MB", "MR", "B", "MIK"] + (["MCplus"] if include_sector else [])
    pairs = [("MB", "MR"), ("B", "MIK")] + ([("MCplus", "B")] if include_sector else [])
    records, tests = [], []
    lock = (root / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for h in [30, 60]:
        frames = {(n, s): [] for n in names for s in (42, 43, 44)}
        for w in range(5):
            p = v.get_panel(h, w, 69)
            saved = v.read(old / f"inputs/{h}_69_{w}.json")
            if any(
                saved[k] != p.audit[k]
                for k in (
                    "codes",
                    "industries",
                    "window",
                    "fit_end_exclusive",
                    "labels",
                    "fallback",
                    "counts",
                )
            ):
                raise ValueError("原始切分或输入不同")
            for (n, s), series in frames.items():
                if s == 42 and n != "B":
                    folder = v.jobdir(old, h, w, n, s)
                    f, _ = v.verify_baseline(folder, p, n, pins[f"{h}-{n}-{w}"])
                elif n in ["MR", "MCplus"]:
                    dest = v.jobdir(root, h, w, n, s)
                    if n == "MR":
                        v.execute(root, fp, p, n, s, fit, device)
                        f = v.verify_new(dest, [fp, h, w, n, s], p)
                    else:
                        run_arm(root, p, n, s, fp, fit, device)
                        f = load_new(root, fp, h, w, n, s, p, p.reference())
                        seal = dest / "sha256.json"
                        data = {
                            str(a.relative_to(dest)): v.digest(a)
                            for a in dest.rglob("*")
                            if a.is_file() and a != seal
                        }
                        if seal.exists() and v.read(seal) != data:
                            raise ValueError("行业模型存档变更")
                        atomic_json(data, seal)
                    print("checked", h, w, n, s, flush=True)
                else:
                    f = v.verify_new(v.jobdir(prev, h, w, n, s), [fp, h, w, n, s], p)
                series.append(f)
        for s in (42, 43, 44):
            items = {n: aggregate(frames[n, s]) for n in names}
            scores = {}
            for n, (_, _, count, values, _) in items.items():
                assert count.sum() == v.CFG["expected_rows"][str(h)]["69"]
                scores[n] = {
                    k: float(np.mean(x.sum(0) / count.sum(0)))
                    for k, x in values.items()
                }
            for n, val in scores.items():
                rank = 1 + sum(x["qlike"] < val["qlike"] for x in scores.values())
                records.append(dict(h=h, seed=s, arm=n, rank=rank, **val))
            for a, b in pairs:
                tests.extend(
                    r
                    for r in compare(
                        items[a], items[b], dict(h=h, seed=s, base=a, new=b)
                    )
                    if r["block_days"] == 5
                )
        del frames
    for s in (42, 43, 44):
        for metric in ("qlike", "log_mse"):
            group = [r for r in tests if r["metric"] == metric and r["seed"] == s]
            assert len(group) == len(pairs) * 2
            holm_adjust(group)
            for r in group:
                r["planned_family_size"] = len(group)
    out = root / ("with_sector" if include_sector else "pool")
    out.mkdir(exist_ok=True)
    table = pl.DataFrame(records)
    table.write_csv(out / "by_seed.csv")
    table.group_by("h", "arm").agg(
        pl.col("qlike").mean(),
        pl.col("qlike").std().alias("sd"),
        pl.col("log_mse").mean(),
        pl.col("rank").mean().alias("mean_rank"),
        (pl.col("rank") == 1).sum().alias("wins"),
    ).sort("h", "qlike").write_csv(out / "ranking.csv")
    results = pl.DataFrame(tests)
    results.write_csv(out / "paired.csv")
    results.group_by("h", "base", "new", "metric").agg(
        pl.col("improvement").mean(),
        pl.col("improvement").std().alias("sd"),
        (pl.col("improvement") > 0).sum().alias("positive_seeds"),
    ).sort("metric", "h", "base").write_csv(out / "stability.csv")
    atomic_json(
        dict(
            status="passed",
            series=len(records),
            comparisons=len(tests),
            models=names,
            fingerprint=fp,
        ),
        out / "validation.json",
    )
    lock.close()
    return out


if __name__ == "__main__":
    assert torch.cuda.is_available(), "请选择 GPU 运行时"
    torch.set_num_threads(2)
    v.verify_hashes(
        {v.BASE / f["path"]: f["sha256"] for f in v.read(v.MANIFEST)["files"]}
    )
    directory = Path(sys.argv[1])
    pins = v.read(v.FROZEN)
    pins.update(v.read(Path("mr_pins.json")))
    print(compute(directory, sys.argv[2] == "sector", pins, "cuda"))
