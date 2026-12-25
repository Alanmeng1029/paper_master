"""Compare complete five-window sets only. Missing windows never shrink the testing family."""

import sys
from functools import lru_cache
import numpy as np
import polars as pl
from .io import atomic_json
from .linkage_data import CFG, ARMS, canonical, get_panel, groups
from .linkage_run import check_marker, jobdir, read
from .postdefense import digest, job_name, PROJECT
from .postdefense_train import checked_predictions
from .postdefense_report import holm_with_missing

sys.path.insert(0, str(PROJECT / "scripts"))
from report_fixed81_sample_heterogeneity import build_bootstrap_weights
from report_industry_existing_robustness import (
    bootstrap_statistics,
    inference,
    loss_matrices,
)

V2_PAIRS = {
    m: [
        [f"{m}_{a}", f"{m}_{b}"]
        for a, b in [("B", "I"), ("I", "IK"), ("K", "IK"), ("B", "IK"), ("I", "K")]
    ]
    for m in ["ols", "lstm", "xgboost"]
}


def load_v2(old, h, w, name, ref):
    model, scheme = name.split("_")
    job = dict(horizon=h, window=w, model=model, scheme=scheme, pool=69)
    path = old / "runs" / job_name(job)
    marker = read(path / "complete.json")
    identity = marker["identity"]
    if identity["freeze_hash"] != CFG["v2_sha256"] or any(
        identity["job"][k] != v for k, v in job.items()
    ):
        raise ValueError("V2 job or freeze mismatch")
    f = path / "predictions.parquet"
    if digest(f) != marker["hashes"]["predictions.parquet"]:
        raise ValueError("bad V2 forecast")
    return checked_predictions(pl.read_parquet(f), ref)


def load_new(root, fp, h, w, name, seed, panel, ref):
    folder = jobdir(root, h, w, name, seed)
    identity = [fp, h, w, name, seed]
    chunks = groups(ARMS[name], panel.labels)
    check_marker(
        folder,
        identity,
        ["predictions.parquet"] + [f"g{g}/complete.json" for g in range(len(chunks))],
    )
    artifacts = (
        ["model.ubj"] if ARMS[name].model == "tree" else ["weights.pt", "stats.npz"]
    )
    for i, members in enumerate(chunks):
        check_marker(
            folder / f"g{i}",
            identity + [members.tolist()],
            ["fit.json", "predictions.parquet", *artifacts],
        )
    return checked_predictions(pl.read_parquet(folder / "predictions.parquet"), ref)


def ensemble(frames, ref):
    if len(frames) != 3:
        raise ValueError("need three checked seeds")
    # Average variance forecasts, then return to log units.
    pred = np.logaddexp.reduce(
        [f["prediction_log_rv"].to_numpy() for f in frames], axis=0
    ) - np.log(3.0)
    return checked_predictions(
        frames[0].with_columns(pl.Series("prediction_log_rv", pred)), ref
    )


def aggregate(frames):
    blocks = [loss_matrices(f, ["qlike", "log_mse"]) for f in frames]
    dates = [d for b in blocks for d in b[0]]
    stocks = blocks[0][1]
    if dates != sorted(set(dates)) or any(b[1] != stocks for b in blocks):
        raise ValueError("inconsistent windows")
    count = np.vstack([b[2] for b in blocks])
    metrics = {m: np.vstack([b[3][m] for b in blocks]) for m in ["qlike", "log_mse"]}
    wins = np.array([np.mean(b[3]["qlike"].sum(0) / b[2].sum(0)) for b in blocks])
    return tuple(dates), stocks, count, metrics, wins


@lru_cache(maxsize=3)
def weights(dates, block):
    return build_bootstrap_weights(list(dates), block, CFG["replicates"], 42)


def compare(base, candidate, info):
    dates, stocks, n, v, win = base
    if (
        dates != candidate[0]
        or stocks != candidate[1]
        or not np.array_equal(n, candidate[2])
    ):
        raise ValueError("unmatched sample")
    for block in CFG["blocks"]:
        for metric in ("qlike", "log_mse"):
            diff = v[metric] - candidate[3][metric]
            by, draws = bootstrap_statistics(diff, n, weights(dates, block))
            baseline = np.mean(v[metric].sum(0) / n.sum(0))
            yield dict(
                **info,
                metric=metric,
                block_days=block,
                **inference(by.mean(), draws.mean(1)),
                relative_pct=100 * by.mean() / baseline if baseline else None,
                stocks_won=int((by > 0).sum()),
                qlike_windows_won=int((win > candidate[4]).sum()),
                p_holm=None,
                planned_family_size=None,
            )


def report(root, fp, old=None):
    out = root / ("v2_recheck" if old else "reports")
    out.mkdir(exist_ok=True)
    if old:
        if digest(old / "freeze.json") != CFG["v2_sha256"]:
            raise ValueError("wrong V2")
        if read(old / "reports/validation.json")["status"] != "passed":
            raise ValueError("V2 not validated")
    atomic_json({"status": "checking"}, out / "validation.json")
    families = V2_PAIRS if old else CFG["pairs"]
    names = (
        sorted({a for pairs in families.values() for pair in pairs for a in pair})
        if old
        else list(ARMS)
    )
    coverage, summary, tests, per_stock = [], [], [], []
    for h in [30, 60]:
        records = {}
        for name in names:
            if not old and canonical(name, h) != name:
                continue
            pool = 69 if old else ARMS[name].pool
            seeds = (
                ["v2"]
                if old
                else ["42"] if ARMS[name].model == "tree" else ["42", "43", "44"]
            )
            present = {}
            for seed in seeds:
                active = (
                    list(range(5))
                    if old
                    else [
                        w
                        for w in range(5)
                        if (
                            jobdir(root, h, w, name, int(seed)) / "complete.json"
                        ).exists()
                    ]
                )
                coverage.append(
                    dict(
                        horizon=h,
                        pool=pool,
                        arm=name,
                        seed=seed,
                        completed_windows=len(active),
                        windows=",".join(map(str, active)),
                    )
                )
                if len(active) == 5:
                    present[seed] = []
            if not present:
                continue
            if len(present) == 3:
                present["ensemble"] = []
            for w in range(5):
                p = get_panel(h, w, pool)
                ref = p.reference()
                for seed in present:
                    if old:
                        f = load_v2(old, h, w, name, ref)
                    elif seed == "ensemble":
                        f = ensemble([present[s][-1] for s in seeds], ref)
                    else:
                        f = load_new(root, fp, h, w, name, int(seed), p, ref)
                    present[seed].append(f)
            for seed, frames in present.items():
                item = aggregate(frames)
                records[name, seed] = item
                _, stocks, n, values, win = item
                if int(n.sum()) != CFG["expected_rows"][str(h)][str(pool)]:
                    raise ValueError("row count changed")
                avg = {m: v.sum(0) / n.sum(0) for m, v in values.items()}
                info = dict(pool=pool, horizon=h, arm=name, seed=seed)
                summary.append(
                    dict(
                        **info,
                        rows=int(n.sum()),
                        **{m: a.mean() for m, a in avg.items()},
                        **{f"w{i}_qlike": x for i, x in enumerate(win)},
                    )
                )
                per_stock.extend(
                    dict(**info, ts_code=s, **{m: a[i] for m, a in avg.items()})
                    for i, s in enumerate(stocks)
                )
        for family, pairs in families.items():
            for a, b in pairs:
                if not old:
                    a, b = canonical(a, h), canonical(b, h)
                if a == b:
                    continue
                for seed in (["v2"] if old else ["42", "ensemble"]):
                    if (a, seed) in records and (b, seed) in records:
                        tests.extend(
                            compare(
                                records[a, seed],
                                records[b, seed],
                                dict(
                                    family=family,
                                    horizon=h,
                                    baseline=a,
                                    candidate=b,
                                    seed=seed,
                                ),
                            )
                        )
        weights.cache_clear()
    for family, pairs in families.items():
        size = sum(
            1
            for h in [30, 60]
            for a, b in pairs
            if old or canonical(a, h) != canonical(b, h)
        )
        for seed in ["42", "ensemble", "v2"]:
            chosen = [
                r
                for r in tests
                if r["metric"] == "qlike"
                and r["block_days"] == 5
                and r["family"] == family
                and r["seed"] == seed
            ]
            holm_with_missing(chosen, size)
    for key, rows in [
        ("coverage", coverage),
        ("summary", summary),
        ("comparisons", tests),
        ("per_stock", per_stock),
    ]:
        pl.DataFrame(rows, infer_schema_length=None).write_csv(out / f"{key}.csv")
    lines = [
        "# 联动预测复核" if not old else "# 旧 Colab 预测再评价",
        "仅统计通过完整五窗逐键核验的方案。不同股票池、期限及种子分开解释。探索性历史结果。见 coverage.csv。",
        "",
        "|分钟|股票池|方案|种子|QLIKE|log-MSE|",
        "|---|---|---|---|---|---|",
    ]
    for r in summary:
        lines.append(
            "|{horizon}|{pool}|{arm}|{seed}|{qlike:.6f}|{log_mse:.6f}|".format(**r)
        )
    lines += [
        "",
        "## 主比较",
        "正数为改善。区间为逐项 95% 区间，按检验族与种子分别作 Holm 校正。未运行的比较保留在分母。",
        "",
        "|分钟|种子|基准 → 新方案|改善|区间|校正 p|改善股数|正向窗数|",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in tests:
        if r["p_holm"] is not None:
            lines.append(
                "|{horizon}|{seed}|{baseline} → {candidate}|{improvement:.6f}|[{ci_low:.6f}, {ci_high:.6f}]|{p_holm:.4f}|{stocks_won}|{qlike_windows_won}|".format(
                    **r
                )
            )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    result = dict(
        status="verified_available" if summary else "no_complete_series",
        freeze=fp,
        original_v2=CFG["v2_sha256"] if old else None,
        complete_series=len(summary),
        primary_tests=sum(r["p_holm"] is not None for r in tests),
    )
    atomic_json(result, out / "validation.json")
    print(out, result)
