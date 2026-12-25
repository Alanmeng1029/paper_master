"""Pooled slopes and one intercept per industry x target slot. Run from repo root."""

from pathlib import Path
import numpy as np
import polars as pl
from slot_ols import setup, ld, SCHEMES, WORK, pd, read
from slot_evidence import PAIRS, weights, inference, holm_adjust, loss_matrices
from intraday_volatility.io import atomic_parquet, atomic_json
from intraday_volatility.postdefense_cluster import lag_matrix

OUT = Path(__file__).resolve().parent
DEST = WORK / "industry_slot_v1"
NAMES = list(SCHEMES)


def fit_window(h, w):
    p = ld.get_panel(h, w, 69)
    prior = WORK / "ols" / str(h)
    assert pd.digest(prior / f"{w}.parquet") == read(prior / f"{w}.json")["sha"]
    prev = pl.read_parquet(prior / f"{w}.parquet")
    ref = p.reference()
    assert ref.equals(prev.select(ref.columns))
    bins = p.bins
    names, ind = np.unique(p.labels, return_inverse=True)
    assert len(names) == 15
    t, j = p.splits["test"].T
    assert np.array_equal(p.keys["slot"].to_numpy()[t + 1], (t + 1) % bins)
    train = np.vstack([p.splits["fit"], p.splits["val"]])
    assert train[:, 0].max() + 1 <= t.min()
    # One shared sufficient-statistics matrix for the five nested designs.
    g = bins * len(names)
    k = 20 * bins * 4
    xx = np.zeros((k, k))
    xy = np.zeros(k)
    sums = np.zeros((g, k + 1))
    counts = np.zeros(g)
    vals = np.stack(
        [p.channels[c] for c in ["own", "market", "industry", "cluster"]], axis=2
    )
    hist = np.lib.stride_tricks.sliding_window_view(vals, bins * 20, axis=0).transpose(
        0, 1, 3, 2
    )

    def build(idx):
        t, j = idx.T
        return (
            hist[t - 20 * bins + 1, j].reshape(len(t), k) + 10,
            ind[j] * bins + (t + 1) % bins,
        )

    for i in range(0, len(train), 4096):
        idx = train[i : i + 4096]
        x, groups = build(idx)
        y = p.targets(idx) + 10
        xx += x.T @ x
        xy += x.T @ y
        for b in np.unique(groups):
            flag = groups == b
            sums[b, :-1] += x[flag].sum(0)
            sums[b, -1] += y[flag].sum()
            counts[b] += flag.sum()
    assert counts.min() > 0 and counts.sum() == len(train)
    means = sums / counts[:, None]
    within = xx - sums[:, :-1].T @ means[:, :-1]
    rhs = xy - sums[:, :-1].T @ means[:, -1]
    beta = np.zeros((k, 5))
    # Nested diagnostic. Separate a sector level shift from a sector-specific intraday curve.
    Z = np.column_stack(
        [
            np.repeat(np.eye(len(names)), bins, axis=0),
            np.tile(np.eye(bins)[:, 1:], (len(names), 1)),
        ]
    )
    zz = Z.T @ (counts[:, None] * Z)
    zs = Z.T @ sums
    res = np.linalg.solve(zz, zs)
    additive = xx - zs[:, :-1].T @ res[:, :-1]
    add_rhs = xy - zs[:, :-1].T @ res[:, -1]
    add_beta = np.zeros_like(beta)
    checks = []
    for col, (name, cs) in enumerate(SCHEMES.items()):
        active = np.array([4 * i + c for i in range(20 * bins) for c in cs])
        m = within[np.ix_(active, active)]
        ev = np.linalg.eigvalsh(m)
        assert ev[0] > ev[-1] * len(m) * np.finfo(float).eps
        b = np.linalg.solve(m, rhs[active])
        beta[active, col] = b
        # Cross-check by explicit cell indicator normal equations (no intercept).
        full = np.block(
            [
                [xx[np.ix_(active, active)], sums[:, active].T],
                [sums[:, active], np.diag(counts)],
            ]
        )
        alt = np.linalg.solve(full, np.r_[xy[active], sums[:, -1]])
        ours = np.r_[b, means[:, -1] - means[:, active] @ b]
        err = float(np.max(abs(alt - ours)))
        assert err < 1.0e-7
        sub = additive[np.ix_(active, active)]
        assert np.linalg.eigvalsh(sub)[0] > 1e-7
        add_beta[active, col] = np.linalg.solve(sub, add_rhs[active])
        checks.append(
            dict(
                h=h,
                w=w,
                scheme=name,
                rows_fit=len(train),
                rows_test=len(t),
                cells=g,
                min_cell=int(min(counts)),
                columns=len(alt),
                condition=float(np.sqrt(ev[-1] / ev[0])),
                max_beta_diff=err,
            )
        )
    alpha = means[:, [-1]] - means[:, :-1] @ beta
    add_alpha = Z @ (res[:, [-1]] - res[:, :-1] @ add_beta)
    add_pred = []
    pred = []
    for i in range(0, len(t), 8192):
        x, groups = build(p.splits["test"][i : i + 8192])
        pred.append(x @ beta + alpha[groups] - 10)
        add_pred.append(x @ add_beta + add_alpha[groups] - 10)
    pred = np.vstack(pred)
    assert np.isfinite(pred).all()
    for s in range(69):
        tt = t[j == s]
        xx2 = lag_matrix(vals[:, s, :], h)[tt - 20 * bins + 1] + 10
        got = xx2 @ beta + alpha[ind[s] * bins + p.keys["slot"].to_numpy()[tt + 1]] - 10
        np.testing.assert_allclose(got, pred[j == s], atol=1e-9, rtol=0)
    wide = prev.hstack(pl.DataFrame(pred, schema=[s + "_cell" for s in NAMES]))
    wide = wide.hstack(
        pl.DataFrame(np.vstack(add_pred), schema=[s + "_add" for s in NAMES])
    )
    atomic_parquet(wide, DEST / f"{h}_{w}.parquet")
    np.savez(
        DEST / f"{h}_{w}.npz",
        beta=beta,
        alpha=alpha,
        add_beta=add_beta,
        add_alpha=add_alpha,
        counts=counts,
        industries=names,
    )
    print(h, w, len(t), flush=True)
    return wide, checks


def main():
    setup()
    DEST.mkdir(parents=True, exist_ok=True)
    audits = []
    tests = []
    summ = []
    perstock = []
    for h in [30, 60]:
        frames = []
        for w in range(5):
            f, check = fit_window(h, w)
            frames.append(f)
            audits += check
        f = pl.concat(frames)
        assert (
            f.height == ld.CFG["expected_rows"][str(h)]["69"]
            and f.select([k for k in pd.KEYS if k != "window"]).n_unique() == f.height
        )
        fields = [n + s for s in ["", "_slot", "_cell", "_add"] for n in NAMES]
        labels = dict(zip(ld.get_panel(h, 4, 69).codes, ld.get_panel(h, 4, 69).labels))
        for metric in ["qlike", "log_mse"]:
            losses = f.select("trade_date", "ts_code", "window")
            for key in fields:
                err = (f["target_log_rv"] - f[key]).to_numpy()
                loss = np.expm1(err) - err if metric == "qlike" else err**2
                assert np.isfinite(loss).all()
                losses = losses.with_columns(pl.Series(key, loss))
            dates, codes, n, V = loss_matrices(losses, fields)
            assert len(codes) == 69 and len(dates) == 1081
            mu = {key: val.sum(0) / n.sum(0) for key, val in V.items()}
            win = (
                losses.group_by("window", "ts_code")
                .agg(pl.col(fields).mean())
                .group_by("window")
                .agg(pl.col(fields).mean())
                .sort("window")
            )
            for k, m in mu.items():
                summ.append(
                    dict(
                        h=h,
                        metric=metric,
                        model=k,
                        loss=m.mean(),
                        **{f"w{i}": a for i, a in enumerate(win[k])},
                    )
                )
                perstock.extend(
                    dict(
                        h=h,
                        metric=metric,
                        model=k,
                        ts_code=c,
                        industry=labels[c],
                        loss=v,
                    )
                    for c, v in zip(codes, m)
                )
            for block in [5, 1, 10]:
                W = weights(tuple(dates), block)
                norm = W @ n
                assert norm.min() > 0
                boot = {k: ((W @ v) / norm).mean(1) for k, v in V.items()}
                for a, b in PAIRS + [("B", "K")]:
                    for test, terms in [
                        ("cell", [(a + "_cell", 1), (b + "_cell", -1)]),
                        ("add", [(a + "_add", 1), (b + "_add", -1)]),
                        (
                            "change_vs_add",
                            [
                                (a + "_cell", 1),
                                (b + "_cell", -1),
                                (a + "_add", -1),
                                (b + "_add", 1),
                            ],
                        ),
                        (
                            "change_vs_slot",
                            [
                                (a + "_cell", 1),
                                (b + "_cell", -1),
                                (a + "_slot", -1),
                                (b + "_slot", 1),
                            ],
                        ),
                    ]:
                        d = sum(mu[k] * sign for k, sign in terms)
                        ww = sum(win[k].to_numpy() * sign for k, sign in terms)
                        samples = sum(boot[k] * sign for k, sign in terms)
                        tests.append(
                            dict(
                                h=h,
                                metric=metric,
                                block=block,
                                test=test,
                                pair=f"{a}->{b}",
                                family=(
                                    "main"
                                    if (a, b) in PAIRS[:4]
                                    else (
                                        "secondary"
                                        if (a, b) in PAIRS
                                        else "exploratory"
                                    )
                                ),
                                **inference(d.mean(), samples),
                                p_holm=None,
                                wins=int((d > 0).sum()),
                                windows=int((ww > 0).sum()),
                                pct=(
                                    100 * d.mean() / mu[a + "_cell"].mean()
                                    if test == "cell"
                                    else None
                                ),
                            )
                        )
        weights.cache_clear()
    for family in ["main", "secondary", "exploratory"]:
        for test in ["cell", "change_vs_slot", "add", "change_vs_add"]:
            holm_adjust(
                [
                    r
                    for r in tests
                    if r["metric"] == "qlike"
                    and r["block"] == 5
                    and r["family"] == family
                    and r["test"] == test
                ]
            )
    for file, rows in [
        ("audit", audits),
        ("tests", tests),
        ("scores", summ),
        ("stocks", perstock),
    ]:
        pl.DataFrame(rows, infer_schema_length=None).write_csv(OUT / f"{file}.csv")
    atomic_json(
        dict(
            status="passed",
            fits=len(audits),
            additional_additive=len(audits),
            max_diff=max(r["max_beta_diff"] for r in audits),
            hashes={f.name: pd.digest(f) for f in DEST.iterdir() if f.is_file()},
        ),
        OUT / "validation.json",
    )


if __name__ == "__main__":
    main()
