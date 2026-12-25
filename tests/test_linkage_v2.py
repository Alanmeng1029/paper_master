"""Small synthetic forecasts and CPU smoke tests. Never fit production data."""

from collections import Counter
import numpy as np
import polars as pl
import pytest
import torch
from test_linkage import sample
from intraday_volatility import linkage_v2 as v, linkage_v2_report as rep
from intraday_volatility.linkage_neural import Forecast, fit
from intraday_volatility.io import atomic_json


def test_exact_plan():
    jobs = v.plan()
    assert list(dict.fromkeys(j[0] for j in jobs)) == ["bridge", "slot", "lstm", "gru"]
    assert Counter(j[0] for j in jobs) == dict(bridge=10, gru=80, slot=30, lstm=40)
    assert {j[1:] for j in jobs} == {
        (h, w, n, s)
        for h in (30, 60)
        for w in range(5)
        for n in ("B", "GB", "MB", "MIK", "LB", "LD", "LA_slot", "LB_slot", "LD_slot")
        for s in (
            [42] if n.endswith("_slot") else [42, 43, 44] if n == "B" else [43, 44]
        )
    }
    assert v.replace(v.spec("B"), scope="sector") == v.ARMS["MCplus"]
    assert all(v.spec(n + "_slot") == v.ARMS[n] for n in ("LA", "LB", "LD"))
    expected = {f"{h}-{n}-{w}" for h in v.V2["horizons"]
                for n in v.V2["reuse42"] for w in v.V2["windows"]}
    assert len(expected) == 70
    if v.FROZEN.exists():
        assert set(v.read(v.FROZEN)) == expected


@pytest.mark.parametrize("h", [30, 60])
def test_slots_and_replay(h, tmp_path, monkeypatch):
    p = sample(h)
    net = Forecast(v.spec("LA"), p.bins, 2, target_slot=True)
    with torch.no_grad():
        net.slot_bias.copy_(torch.arange(1, p.bins))
    slots = torch.tensor(p.keys["slot"].to_numpy())
    assert net.adjusted_center(
        torch.zeros(2), slots[torch.tensor([p.bins // 2, p.bins])]
    ).tolist() == [p.bins // 2, 0]
    monkeypatch.setitem(v.CFG, "epochs", 1)
    used = []
    original = Forecast.adjusted_center

    def record(self, center, slot):
        if not self.training and slot is not None:
            used.append(slot.cpu().numpy())
        return original(self, center, slot)

    monkeypatch.setattr(Forecast, "adjusted_center", record)
    for name in ("B", "LA_slot", "LB_slot", "LD_slot"):
        assert v.execute(tmp_path, "fp", p, name, 42, fit, "cpu") == "trained"
        assert v.execute(tmp_path, "fp", p, name, 42, None, "cpu") == "verified"
        dest = v.jobdir(tmp_path, h, 0, name, 42)
        if name != "B":
            np.testing.assert_array_equal(
                used[-1], slots[p.splits["test"][:, 0] + 1].numpy()
            )
            bias = v.read(dest / "fit.json")["target_slot_log_rv"]
            assert len(bias) == p.bins and bias[0] == 0 and any(bias)
        with pytest.raises(ValueError):
            v.execute(tmp_path, "wrong", p, name, 42, None, "cpu")
        (dest / "weights.pt").write_bytes(b"bad")
        with pytest.raises(ValueError):
            v.execute(tmp_path, "fp", p, name, 42, None, "cpu")


def test_full_synthetic_run(tmp_path, monkeypatch):
    old = tmp_path / "linkage_v1"
    root = tmp_path / "linkage_v2"
    monkeypatch.setattr(v, "get_panel", lambda h, w, pool: sample(h, w))
    monkeypatch.setattr(rep, "get_panel", v.get_panel)
    monkeypatch.setitem(v.CFG, "replicates", 25)
    monkeypatch.setitem(v.CFG, "blocks", [5])
    fake_pins = tmp_path / "pins.json"
    monkeypatch.setattr(v, "FROZEN", fake_pins)
    monkeypatch.setattr(rep, "FROZEN", fake_pins)
    pins = {}
    for h in (30, 60):
        monkeypatch.setitem(
            v.CFG["expected_rows"][str(h)], "69", 5 * len(sample(h).splits["test"])
        )
        for w in range(5):
            p = sample(h, w)
            atomic_json({}, old / f"inputs/{h}_69_{w}.json")
            for i, n in enumerate(v.V2["reuse42"]):
                path = v.jobdir(old, h, w, n, 42)
                path.mkdir(parents=True)
                err = 0.1 + 0.02 * i
                f = p.reference().with_columns(
                    (pl.col("target_log_rv") - err).alias("prediction_log_rv")
                )
                f.write_parquet(path / "predictions.parquet")
                sha = v.digest(path / "predictions.parquet")
                pins[f"{h}-{n}-{w}"] = dict(sha256=sha, qlike=np.expm1(err) - err)
                atomic_json(
                    dict(
                        identity=[v.LEGACY if w == 0 else "linkage_v1", h, w, n, 42],
                        status="passed",
                        hashes={"predictions.parquet": "skipped"},
                        rows=f.height,
                    ),
                    path / "complete.json",
                )
    atomic_json(pins, fake_pins)
    for h in (30, 60):
        for w in range(5):
            p = sample(h, w)
            p.audit = dict.fromkeys(
                (
                    "codes",
                    "industries",
                    "window",
                    "fit_end_exclusive",
                    "labels",
                    "fallback",
                    "counts",
                ),
                [],
            )
            atomic_json(p.audit, old / f"inputs/{h}_69_{w}.json")

    def panel(h, w, pool):
        p = sample(h, w)
        p.audit = v.read(old / f"inputs/{h}_69_{w}.json")
        return p

    monkeypatch.setattr(v, "get_panel", panel)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "test")
    import intraday_volatility.linkage_neural as neural

    calls = []

    def fake(p, arm, members, splits, seed, cfg, dest, device, target_slot):
        calls.append(dest)
        for file in ("weights.pt", "stats.npz"):
            (dest / file).write_bytes(b"test")
        err = (0.03 if target_slot else 0.04) + 0.01 * (seed - 42)
        return p.targets(splits["test"]) - err, {}

    monkeypatch.setattr(neural, "fit", fake)
    manifest = tmp_path / "inputs.json"
    atomic_json(dict(bundle_sha256=v.CFG["input_sha256"], files=[]), manifest)
    monkeypatch.setattr(v, "MANIFEST", manifest)
    monkeypatch.setattr(v, "PROJECT", tmp_path)
    monkeypatch.setattr(v, "CODE", [manifest, fake_pins])
    v.run(tmp_path, "check")
    v.run(tmp_path, "report")
    assert not calls and v.read(root / "status.json")["status"] == "partial"
    v.run(tmp_path, "core")
    assert len(calls) == 80 and len(set(calls)) == 80
    core_status = v.read(root / "status.json")
    assert core_status["status"] == "core_passed"
    assert core_status["completed_stages"] == ["bridge", "slot", "lstm"]
    assert pl.read_csv(root / "reports/decomposition.csv").height == 4
    assert pl.read_csv(root / "reports/seed_stability.csv").height == 4
    v.run(tmp_path, "all")
    assert len(calls) == 160 and len(set(calls)) == 160
    status = v.read(root / "status.json")
    assert status["status"] == "all_passed"
    assert status["completed_stages"] == ["bridge", "slot", "lstm", "gru"]
    table = pl.read_csv(root / "reports/primary.csv")
    assert table.height == 68
    diff = table.filter(
        (pl.col("family") == "change") & (pl.col("baseline") == "LA→LB")
    )
    np.testing.assert_allclose(
        diff["improvement"].to_numpy(), np.expm1(0.1) - 0.1 - np.expm1(0.12) + 0.12
    )
    assert diff["relative_pct"].null_count() == 2
    bridge = pl.read_csv(root / "reports/decomposition.csv")
    np.testing.assert_allclose(
        bridge["total_pct"], bridge["pool_pct"] + bridge["inputs_pct"]
    )
    v.run(tmp_path, "all")
    assert len(calls) == 160
    (v.jobdir(old, 30, 0, "LA", 42) / "predictions.parquet").write_bytes(b"bad")
    with pytest.raises(ValueError, match="wrong v1"):
        v.run(tmp_path, "check")
    rep.weights.cache_clear()
