"""No production fits. Run tree smoke in a separate interpreter on macOS."""

import datetime as dt
import json, sys, os, subprocess
from pathlib import Path
import numpy as np
import polars as pl
import pytest

from intraday_volatility import linkage_data as data
from intraday_volatility.linkage_run import queue, run_arm, jobdir
from intraday_volatility.postdefense_train import checked_predictions


def sample(h=60, w=0):
    bins = 240 // h
    days = 27
    dates = [dt.date(2023, 1, 1) + dt.timedelta(days=i + 30 * w) for i in range(days)]
    slots = np.tile(np.arange(bins), days)
    keys = pl.DataFrame(
        dict(
            trade_date=[d for d in dates for _ in range(bins)],
            slot=slots,
            session=np.where(slots < bins // 2, "AM", "PM"),
            time_block=slots % (bins // 2),
        )
    )
    values = np.random.default_rng(11).normal(-10, 0.5, (len(slots), 4))
    zero = np.zeros_like(values, dtype=bool)
    zero[24 * bins + 2, 1] = True
    splits = data.split_indices(zero, bins, (20, 24, 27), 2)
    names = {n for fields in data.INPUTS.values() for n in fields}
    return data.Panel(
        h,
        w,
        keys,
        np.array(list("abcd")),
        np.array(list("xxyy")),
        {key: values.copy() for key in names},
        splits,
        {},
    )


def test_windows_and_mask():
    p = sample()
    t, j = p.splits["test"].T
    assert t.min() == 96 and t.max() == 106 and len(t) == 42
    assert not np.isin(t[j == 1], [97, 98]).any()
    assert p.splits["val"][:, 0].max() + 1 == t.min()
    assert np.array_equal(p.reference()["target_log_rv"], p.channels["own"][t + 1, j])
    assert len(data.groups(data.ARMS["LCi"], p.labels)) == 2
    assert len(queue(["scale", "loss"], 60, [42])) == 7
    assert len(queue(["scale", "loss"], 30, [42])) == 8
    assert len(queue(["tree"], 30, [42, 43, 44])) == 2


def test_residual_train_only():
    x = sample().channels["own"]
    m = x.mean(1)
    fit = np.arange(len(x)) < 60
    r, b = data.residualize(x, m, fit)
    np.testing.assert_allclose(m[fit] @ r[fit], 0, atol=1e-8)
    x[~fit] += 100
    np.testing.assert_array_equal(data.residualize(x, m, fit)[1], b)


def test_objective_and_normalization():
    import torch
    from intraday_volatility.linkage_neural import row_loss, moments

    x = sample().channels["own"]
    idx = sample().splits["fit"]
    mu, s = moments(x[:, :, None], x, idx, True)
    x[90:] += 33
    np.testing.assert_array_equal(
        moments(x[:, :, None], x, idx, True), np.stack([mu, s])
    )
    center, scale = torch.tensor([-10.0]), torch.tensor([2.0])
    p, y = torch.tensor([0.5]), torch.tensor([-8.0])
    assert row_loss(p, y, center, scale, "qlike").item() == pytest.approx(np.exp(1) - 2)
    assert row_loss(p, y, center, scale, "mse").item() == pytest.approx(0.25)


@pytest.mark.parametrize("bins", [4, 8])
def test_shapes_and_causal_filters(bins):
    import torch
    from intraday_volatility.linkage_neural import Forecast

    for arm in data.ARMS.values():
        if arm.model == "tree":
            continue
        model = Forecast(arm, bins, 2)
        x = torch.randn(2, 20 * bins, len(data.INPUTS[arm.scheme]))
        assert model(x).shape == (2,)
        if model.msa:
            assert model.msa.kernels == [3 * bins, 5 * bins, 10 * bins]
            a = x[:, None, :, 0]
            b = a.clone()
            b[:, :, 30:] += 20
            for branch in model.msa.branches:
                torch.testing.assert_close(branch(a)[:, :, :30], branch(b)[:, :, :30])


def test_unfold_window_matches_gather():
    import torch

    rng = torch.Generator().manual_seed(7)
    for bins in (4, 8):
        history = 20 * bins
        x = torch.randn(history + 25, 5, 3, generator=rng)
        offsets = torch.arange(1 - history, 1)
        t = torch.tensor([history - 1, history, history + 10, history + 23])
        j = torch.tensor([0, 4, 2, 1])
        expected = x[t[:, None] + offsets, j[:, None]]
        x_win = x.transpose(0, 1).contiguous().unfold(1, history, 1)
        actual = x_win[j, t - (history - 1)].transpose(1, 2).contiguous()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fit_reload_sector_resume_and_corruption(tmp_path, monkeypatch):
    from intraday_volatility.linkage_neural import fit

    monkeypatch.setitem(data.CFG, "epochs", 1)
    monkeypatch.setitem(data.CFG, "lr_grid", [0.001, 0.0003])
    for name in ["LCplus", "MB", "L0", "MIK"]:
        p = sample(30)
        run_arm(tmp_path, p, name, 42, "test", fit, "cpu")
        run_arm(tmp_path, p, name, 42, "test", None, "cpu")
    # Backward compatibility: legacy SHA string in identity[0] still skips cleanly.
    lc_marker = jobdir(tmp_path, 30, 0, "LCplus", 42) / "complete.json"
    meta = json.loads(lc_marker.read_text())
    meta["identity"][0] = "legacy_sha_string"
    lc_marker.write_text(json.dumps(meta))
    run_arm(tmp_path, sample(30), "LCplus", 42, "linkage_v1", None, "cpu")
    folder = jobdir(tmp_path, 30, 0, "LCplus", 42)
    (folder / "g1" / "weights.pt").unlink()
    with pytest.raises(ValueError):
        run_arm(tmp_path, p, "LCplus", 42, "test", None, "cpu")


def test_tree_in_separate_process(tmp_path):
    cmd = """from test_linkage import *
from intraday_volatility.linkage_tree import fit
data.CFG.update(trees=4,tree_depths=[2,3])
for name in ('XS','XU'):run_arm(Path(sys.argv[1]),sample(),name,42,'test',fit,'cpu')
"""
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            [str(data.PROJECT / p) for p in ("src", "scripts", "tests")]
        ),
    )
    subprocess.run([sys.executable, "-c", cmd, str(tmp_path)], check=True, env=env)


def test_reporting(tmp_path, monkeypatch):
    from intraday_volatility import linkage_report as rep

    monkeypatch.setattr(rep, "get_panel", lambda h, w, pool: sample(h, w))
    monkeypatch.setitem(data.CFG, "replicates", 30)
    monkeypatch.setitem(data.CFG, "blocks", [5])
    monkeypatch.setitem(data.CFG["expected_rows"]["60"], "69", 210)

    def fake(panel, arm, members, splits, seed, cfg, dest, device):
        for name in ("weights.pt", "stats.npz"):
            (dest / name).write_bytes(b"synthetic")
        return panel.targets(splits["test"]) + (0.2 if arm.loss == "mse" else 0.1), {}

    for w in range(5):
        for s in [42, 43, 44]:
            for name in ["L0", "LQ"]:
                run_arm(tmp_path, sample(60, w), name, s, "test", fake, "cpu")
    run_arm(tmp_path, sample(30, 0), "L0", 42, "test", fake, "cpu")
    rep.report(tmp_path, "test")
    result = json.loads((tmp_path / "reports/validation.json").read_text())
    assert result["complete_series"] == 8 and result["primary_tests"] == 2
    df = pl.read_csv(tmp_path / "reports/comparisons.csv")
    assert (df["improvement"] > 0).all() and df["planned_family_size"].max() == 8
    frame = sample().reference()
    with pytest.raises(ValueError):
        checked_predictions(
            frame.head(10).with_columns(pl.lit(0.0).alias("prediction_log_rv")), frame
        )
    rep.weights.cache_clear()


def test_old_forecasts_require_matching_labels_and_hashes(tmp_path):
    from intraday_volatility.linkage_report import load_v2
    from intraday_volatility.postdefense import digest, job_name

    job = dict(horizon=30, window=0, model="lstm", scheme="B", pool=69)
    folder = tmp_path / "runs" / job_name(job)
    folder.mkdir(parents=True)
    ref = sample(30).reference()
    f = folder / "predictions.parquet"
    ref.with_columns(pl.col("target_log_rv").alias("prediction_log_rv")).write_parquet(
        f
    )
    meta = dict(
        identity=dict(job=job, freeze_hash=data.CFG["v2_sha256"]),
        hashes={f.name: digest(f)},
    )
    (folder / "complete.json").write_text(json.dumps(meta))
    assert load_v2(tmp_path, 30, 0, "lstm_B", ref).height == ref.height
    with pytest.raises(ValueError):
        load_v2(tmp_path, 30, 0, "lstm_B", ref.head(1))
    f.write_bytes(b"bad")
    with pytest.raises(ValueError):
        load_v2(tmp_path, 30, 0, "lstm_B", ref)


def test_actual_grid_when_packaged():
    if not (
        data.BASE
        / "observations_fixed81_zero_flags/horizon=30/market_observations.parquet"
    ).exists():
        pytest.skip("run from the unpacked Colab package")
    from intraday_volatility.postdefense import stock_features
    from intraday_volatility.fixed81_neural_data import split_for_neural

    for h in [30, 60]:
        p = data.get_panel(h, 0, 69)
        inputs, keys, classes, windows = data.raw_panel(h)
        zero = inputs["zero"][:, classes["industry_core_member"].to_numpy()]
        frame = stock_features(
            dict(scheme="IK", horizon=h, model="lstm"),
            p.codes[0],
            0,
            keys,
            p.channels,
            zero,
        )
        calendar = keys["trade_date"].unique().sort().to_list()
        parts, _ = split_for_neural(frame, calendar, *windows[0], p.bins)
        for name, key in [("fit", "train"), ("val", "validation"), ("test", "test")]:
            idx = p.group_splits([0])[name]
            actual = p.reference(idx)
            assert (
                parts[key]
                .select(actual.columns[:-2] + ["target_log_rv"])
                .equals(actual.drop("window"))
            )
            t = idx[0, 0]
            x = np.column_stack(
                [
                    p.channels[n][t + 1 - 20 * p.bins : t + 1, 0]
                    for n in data.INPUTS["IK"]
                ]
            )
            np.testing.assert_allclose(x.ravel(), parts[key].select("^f_.*$").row(0))


def test_pilot_full_and_resume_in_isolated_worker(tmp_path):
    program = """from test_linkage import *
import intraday_volatility.linkage_run as runner
from intraday_volatility.io import atomic_json
root=Path(sys.argv[1])
data.CFG.update(trees=3,tree_depths=[2])
for w in range(5):
    atomic_json({},root/f'inputs/60_81_{w}.json')
runner.get_panel=lambda h,w,pool: sample(h,w)
def execute(phase): runner.run(root,'synthetic',['tree'],60,[42],phase)
with pytest.raises(ValueError):execute('full')
execute('pilot')
assert not runner.jobdir(root,60,1,'XU',42).exists()
execute('full')
marker=runner.jobdir(root,60,4,'XU',42)/'complete.json'
ts=marker.stat().st_mtime_ns
execute('full')
assert marker.stat().st_mtime_ns==ts
"""
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            [str(data.PROJECT / p) for p in ("src", "scripts", "tests")]
        ),
    )
    subprocess.run([sys.executable, "-c", program, str(tmp_path)], check=True, env=env)
