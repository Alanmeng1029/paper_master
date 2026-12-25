from datetime import date, timedelta
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from intraday_volatility.postdefense_cluster import fit_partition, loo_channel, lag_matrix
from intraday_volatility.postdefense_models import sequence_model
from intraday_volatility.postdefense import matrix, select_jobs, stock_features
from intraday_volatility.postdefense_train import checked_predictions
from intraday_volatility.postdefense_report import comparison_specs, holm_with_missing
from intraday_volatility.author_protocol import reference_features


def cluster_fixture():
    rng = np.random.default_rng(12)
    common = rng.normal(size=(500, 4))
    values = np.repeat(common, 5, axis=1) + .15 * rng.normal(size=(500, 20))
    slots = np.arange(500) % 4
    values += slots[:, None] + np.arange(20)[None, :] * .3
    return values, slots, np.arange(500) < 300


def test_fit_cannot_read_validation_or_test():
    x, slots, fit = cluster_fixture()
    first = fit_partition(x, slots, fit)
    x[~fit] = np.nan
    second = fit_partition(x, slots, fit)
    for key in ("labels", "random_labels", "slot_means", "scales"):
        np.testing.assert_array_equal(first[key], second[key])
    assert sorted(first["group_sizes"]) == sorted(np.unique(first["random_labels"], return_counts=True)[1])


def test_constant_stock_singleton_and_loo_fallback():
    x, slots, fit = cluster_fixture()
    x[:, 0] = slots + 5.
    part = fit_partition(x, slots, fit)
    assert not part["regular"][0]
    k, peers, fallback = loo_channel(x, part["labels"])
    assert fallback[0] and peers[0] == 19
    np.testing.assert_allclose(k[:, 0], x[:, 1:].mean(1))
    altered = x.copy(); altered[:, 0] += 123
    np.testing.assert_allclose(loo_channel(altered, part["labels"])[0][:, 0], k[:, 0])
    with pytest.raises(ValueError, match="nonfinite"):
        altered[0, 1] = np.nan
        loo_channel(altered, part["labels"])


@pytest.mark.parametrize("horizon", [30, 60])
@pytest.mark.parametrize("model", ["ols", "har"])
def test_numpy_feature_oracle_parity_and_future_isolation(horizon, model):
    own = np.random.default_rng(42).normal(size=400)
    market = np.random.default_rng(1).normal(size=400)
    history = 20 * (240 // horizon)
    expected = reference_features(own, market, np.zeros(400), horizon=horizon, model=model, augmented=True)
    actual = lag_matrix(np.column_stack((own, market)), horizon, model)
    np.testing.assert_allclose(actual, expected[history - 1:-1], rtol=1e-12, atol=1e-12)
    changed = np.column_stack((own, market)); changed[300:] += 200
    np.testing.assert_array_equal(actual[:300 - history + 1], lag_matrix(changed, horizon, model)[:300 - history + 1])


@pytest.mark.parametrize("architecture", ["attention", "grn", "attention_grn"])
def test_extended_model_bypass_and_reload(architecture, tmp_path):
    torch.manual_seed(42)
    baseline = sequence_model(20, 16)
    extended = sequence_model(20, 16, architecture)
    extended.load_state_dict(baseline.state_dict(), strict=False)
    x = torch.randn(3, 320)
    with torch.no_grad():
        torch.testing.assert_close(extended(x, bypass_grn=True, attention_mode="last"), baseline(x), atol=0, rtol=0)
        pred, weights, gate = extended(x, diagnostics=True)
        if weights is not None:
            torch.testing.assert_close(weights.sum(1), torch.ones(3))
        if gate is not None:
            assert torch.all((gate >= 0) & (gate <= 1))
    torch.save(extended.state_dict(), tmp_path / "weights.pt")
    restored = sequence_model(20, 16, architecture)
    restored.load_state_dict(torch.load(tmp_path / "weights.pt", weights_only=True))
    torch.testing.assert_close(extended(x), restored(x))
    assert sum(p.numel() for p in extended.parameters()) > sum(p.numel() for p in baseline.parameters())


def test_matrix_scope_and_missing_family_adjustment():
    jobs = matrix()
    assert len(jobs) == 330  # 290 planned + 40 frozen69 B/I reference cells.
    assert len({json.dumps({k:v for k,v in j.items() if k!='stages'}, sort_keys=True) for j in jobs}) == len(jobs)
    a = SimpleNamespace(phase="pilot", horizon=None, window=None, stage=None)
    pilot = select_jobs(a)
    assert len(pilot) == 33 and all(j["window"] == 0 and j["horizon"] == 30 for j in pilot)
    rows = [dict(p_raw=.01), dict(p_raw=.03)]
    holm_with_missing(rows, 6)
    assert rows[0]["p_holm"] == .06 and rows[1]["p_holm"] == .15
    assert sum(s["family"] == "P5" for s in comparison_specs()) == 18


def test_prediction_keys_not_intersected():
    f = pl.DataFrame(dict(ts_code=["a", "a"], trade_date=[date(2020,1,1)]*2,
                         target_trade_date=[date(2020,1,1)]*2, session=["AM", "PM"], time_block=[0,0],
                         window=[0,0], target_log_rv=[1.,2.], prediction_log_rv=[.5,2.]))
    out = checked_predictions(f)
    np.testing.assert_allclose(out["qlike"], [np.exp(.5)-1-.5, 0])
    with pytest.raises(ValueError, match="keys"):
        checked_predictions(f.head(1), f)
    with pytest.raises(ValueError, match="duplicate"):
        checked_predictions(pl.concat([f,f]))


def test_tree_worker_does_not_import_neural_runtime():
    import sys
    code = 'import sys; import intraday_volatility.postdefense_train; assert "torch" not in sys.modules; print("isolated")'
    result = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert result.stdout.strip() == "isolated"


@pytest.mark.parametrize("horizon,model", [(30,"ols"),(60,"ols"),(30,"har"),(60,"har")])
def test_native_auxiliary_channel_parity(tmp_path, horizon, model):
    binary = Path("rust/target/release/intraday-vol-features-v3-rust").resolve()
    n, bins = 240, 240 // horizon
    rng = np.random.default_rng(42)
    values = rng.normal(size=(n, 4)); index = np.arange(n)
    stock = pl.DataFrame(dict(trade_date=[date(2020,1,1)+timedelta(days=int(i//bins)) for i in index],
                              slot=index%bins, ts_code=["a"]*n, session=np.where(index%bins<bins//2,"AM","PM"),
                              time_block=(index%(bins//2)).astype(np.int16), is_member=[True]*n, is_observed=[True]*n,
                              rv_zero_before_clip=[False]*n, log_rv=values[:,0], **{"return": np.zeros(n)}))
    stock.write_parquet(tmp_path / "own.parquet")
    for i, name in enumerate(("market", "industry", "cluster"), 1):
        stock.select("trade_date", "slot").with_columns(pl.Series("market_log_rv", values[:,i])).write_parquet(tmp_path / f"{name}.parquet")
    command = [str(binary), "--input", str(tmp_path/"own.parquet"), "--output", str(tmp_path/"out.parquet"),
               "--horizon", str(horizon), "--model", model, "--channels", "own,market,industry,cluster", "--zero-policy", "origin-and-target"]
    for name in ("market", "industry", "cluster"):
        command += [f"--{name}-input", str(tmp_path / f"{name}.parquet")]
    subprocess.run(command, check=True, capture_output=True)
    native = pl.read_parquet(tmp_path / "out.parquet").select(pl.col("^f_.*$")).to_numpy()
    np.testing.assert_allclose(native, lag_matrix(values, horizon, model), atol=1e-12, rtol=1e-12)
