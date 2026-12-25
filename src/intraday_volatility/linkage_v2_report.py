"""Equal-stock inference. Compare the same forecast keys, including paired changes."""

import shutil
import zipfile
import numpy as np
import polars as pl

from .io import atomic_json
from .linkage_report import aggregate, compare, ensemble, weights, holm_with_missing
from .linkage_v2 import (
    V2,
    CFG,
    FROZEN,
    read,
    jobdir,
    verify_new,
    verify_baseline,
    get_panel,
)

SEEDS = ("42", "43", "44")
REPEATED = {n for _, names, seeds in V2["stages"] if 43 in seeds for n in names}


def contrast(a, b):
    dates, stocks, count, values, wins = a
    if dates != b[0] or stocks != b[1] or not np.array_equal(count, b[2]):
        raise ValueError("unmatched sample")
    return (
        dates,
        stocks,
        count,
        {m: x - b[3][m] for m, x in values.items()},
        wins - b[4],
    )


def comparisons(record, h):
    for family, pairs in V2["families"].items():
        for seed in (*SEEDS, "ensemble"):
            planned = [
                names for names in pairs if seed == "42" or set(names) <= REPEATED
            ]
            for names in planned:
                if not all((n, seed) in record for n in names):
                    continue
                series = [record[n, seed] for n in names]
                if len(names) == 4:
                    left, right = contrast(*series[:2]), contrast(*series[2:])
                    a, b = "→".join(names[:2]), "→".join(names[2:])
                else:
                    a, b = names
                    left, right = series
                for row in compare(
                    left,
                    right,
                    dict(family=family, horizon=h, baseline=a, candidate=b, seed=seed),
                ):
                    if len(names) == 4:
                        row["relative_pct"] = None
                    if row["metric"] == "qlike" and row["block_days"] == 5:
                        row["planned_family_size"] = 2 * len(planned)
                    yield row


def series(old, root, fp, h, jobs, pins, coverage):
    panels = [get_panel(h, w, 69) for w in V2["windows"]]
    refs = [p.reference() for p in panels]
    names = sorted(set(V2["reuse42"]) | {n for _, _, _, n, _ in jobs})
    for name in names:
        all_frames = {}
        for seed in SEEDS if name in REPEATED else ("42",):
            reuse = seed == "42" and name in V2["reuse42"]
            paths = [
                jobdir(old if reuse else root, h, p.w, name, int(seed)) for p in panels
            ]
            frames = []
            for p, dest in zip(panels, paths):
                if reuse:
                    frame, _ = verify_baseline(dest, p, name, pins[f"{h}-{name}-{p.w}"])
                elif (dest / "complete.json").is_file():
                    frame = verify_new(dest, [fp, h, p.w, name, int(seed)], p)
                else:
                    continue
                frames.append(frame)
            coverage.append(
                dict(
                    horizon=h,
                    arm=name,
                    seed=seed,
                    source="v1" if reuse else "v2",
                    windows=len(frames),
                )
            )
            if len(frames) == 5:
                all_frames[seed] = frames
                yield name, seed, aggregate(frames)
        if len(all_frames) == 3:
            combined = [
                ensemble([all_frames[s][w] for s in SEEDS], ref)
                for w, ref in enumerate(refs)
            ]
            yield name, "ensemble", aggregate(combined)


def report(old, root, fp, jobs):
    out = root / "reports"
    out.mkdir(exist_ok=True)
    atomic_json({"status": "checking"}, out / "validation.json")
    summary, stocks, tests, coverage, bridge, stability = [], [], [], [], [], []
    pins = read(FROZEN)
    for h in V2["horizons"]:
        record = {}
        for name, seed, item in series(old, root, fp, h, jobs, pins, coverage):
            record[name, seed] = item
            _, codes, count, values, wins = item
            if int(count.sum()) != CFG["expected_rows"][str(h)]["69"]:
                raise ValueError("unexpected coverage")
            avg = {m: x.sum(0) / count.sum(0) for m, x in values.items()}
            info = dict(horizon=h, arm=name, seed=seed)
            summary.append(
                dict(
                    **info,
                    rows=int(count.sum()),
                    **{m: x.mean() for m, x in avg.items()},
                    **{f"w{i}_qlike": v for i, v in enumerate(wins)},
                )
            )
            stocks.extend(
                dict(**info, ts_code=c, **{m: x[i] for m, x in avg.items()})
                for i, c in enumerate(codes)
            )
        tests.extend(comparisons(record, h))
        weights.cache_clear()
        for metric in ("qlike", "log_mse"):
            losses = {
                r["arm"]: r[metric]
                for r in summary
                if r["horizon"] == h and r["seed"] == "42"
            }
            if "B" in losses:
                a, b, c = [losses[n] for n in ("MCplus", "B", "MIK")]
                if abs((a - b) + (b - c) - (a - c)) > 1e-12:
                    raise ValueError("decomposition mismatch")
                bridge.append(
                    dict(
                        horizon=h,
                        metric=metric,
                        seed=42,
                        MCplus=a,
                        B=b,
                        MIK=c,
                        pool=a - b,
                        inputs=b - c,
                        total=a - c,
                        pool_pct=100 * (a - b) / a,
                        inputs_pct=100 * (b - c) / a,
                        total_pct=100 * (a - c) / a,
                    )
                )
    primary = [r for r in tests if r["planned_family_size"] is not None]
    for family in V2["families"]:
        for seed in (*SEEDS, "ensemble"):
            selected = [
                r for r in primary if r["family"] == family and r["seed"] == seed
            ]
            if selected:
                holm_with_missing(selected, selected[0]["planned_family_size"])
    for row in tests:
        if row["seed"] != "42" or row["block_days"] != 5:
            continue
        info = {
            k: row[k] for k in ("horizon", "family", "baseline", "candidate", "metric")
        }
        vals = {
            r["seed"]: r["improvement"]
            for r in tests
            if r["block_days"] == 5 and all(r[k] == v for k, v in info.items())
        }
        if set(SEEDS) <= vals.keys():
            d = [vals[s] for s in SEEDS]
            stability.append(
                dict(
                    **info,
                    seed42=d[0],
                    seed43=d[1],
                    seed44=d[2],
                    mean=np.mean(d),
                    sd=np.std(d, ddof=1),
                    positive=sum(int(x > 0) for x in d),
                    ensemble=vals["ensemble"],
                )
            )
    count = sum(r["windows"] for r in coverage if r["source"] == "v2")
    full = count == 160
    if full and (len(summary), len(primary), len(bridge), len(stability)) != (
        58,
        68,
        4,
        24,
    ):
        raise ValueError(
            f"report incomplete: {len(summary)}, {len(primary)}, {len(bridge)}, {len(stability)}"
        )
    for name, rows in dict(
        summary=summary,
        per_stock=stocks,
        comparisons=tests,
        primary=primary,
        coverage=coverage,
        decomposition=bridge,
        seed_stability=stability,
    ).items():
        pl.DataFrame(rows, infer_schema_length=None).write_csv(out / f"{name}.csv")
    lines = [
        "# 联动预测补充实验",
        f"已核验 {count}/160 个新增拟合。仅统计五窗齐全的序列。历史补充分析。",
        "正数表示 QLIKE 降低。change 行为控制前的增量减控制后的增量，正数表示增量缩小。",
        "按检验族和种子分别跨期限做 Holm 校正。日期块长 5 日。集成先平均方差预测，再计算损失。",
        "B 为全池 plus。MCplus 对照和时段实验仅种子 42。分解百分比统一使用 MCplus 作分母。",
        "",
        "|分钟|种子|比较|改善|校正 p|改善股|改善窗|",
        "|---|---|---|---|---|---|---|",
    ]
    lines.extend(
        "|{horizon}|{seed}|{baseline} → {candidate}|{improvement:.6f}|{p_holm:.4f}|{stocks_won}|{qlike_windows_won}|".format(
            **r
        )
        for r in primary
    )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    for name in ("freeze.json", "v1_audit.json", "plan.csv"):
        shutil.copyfile(root / name, out / name)
    atomic_json(
        dict(
            status="passed" if full else "partial",
            new_fits=count,
            series=len(summary),
            primary_tests=len(primary),
            fingerprint=fp,
        ),
        out / "validation.json",
    )
    tmp = root / "reports.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in (".md", ".csv", ".json") and not f.name.startswith("."):
                z.write(f, "reports/" + f.name)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("report archive corrupted")
    tmp.replace(root / "reports.zip")
    print("reports", count, len(primary), root / "reports.zip", flush=True)
    return count
