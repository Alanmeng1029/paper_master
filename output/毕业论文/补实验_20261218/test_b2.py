"""Run the extra queue end-to-end on tiny synthetic inputs only."""

from pathlib import Path
import sys
import torch
import polars as pl
import numpy as np
import b2
from b2 import v, atomic_json

sys.path.insert(0, str(Path("tests").resolve()))
from test_linkage import sample


def test_both(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    old = tmp_path / "linkage_v1"
    prev = tmp_path / "linkage_v2"
    atomic_json(dict(fingerprint="synthetic"), prev / "freeze.json")
    atomic_json(
        dict(status="passed", fingerprint="synthetic", new_fits=160),
        prev / "reports/validation.json",
    )

    def panel(h, w, pool):
        p = sample(h, w)
        p.audit = dict.fromkeys(
            [
                "codes",
                "industries",
                "window",
                "fit_end_exclusive",
                "labels",
                "fallback",
                "counts",
            ],
            [],
        )
        return p

    monkeypatch.setattr(v, "get_panel", panel)
    monkeypatch.setitem(v.CFG, "epochs", 1)
    monkeypatch.setitem(v.CFG, "blocks", [5])
    monkeypatch.setitem(v.CFG, "replicates", 25)
    pins = {}
    for h in (30, 60):
        for w in range(5):
            p = panel(h, w, 69)
            monkeypatch.setitem(
                v.CFG["expected_rows"][str(h)], "69", 5 * len(p.splits["test"])
            )
            atomic_json(p.audit, old / f"inputs/{h}_69_{w}.json")
            for i, n in enumerate(("MB", "MR", "MCplus", "MIK")):
                folder = v.jobdir(old, h, w, n, 42)
                folder.mkdir(parents=True)
                e = 0.1 + 0.01 * i
                f = p.reference().with_columns(
                    (pl.col("target_log_rv") - e).alias("prediction_log_rv")
                )
                f.write_parquet(folder / "predictions.parquet")
                sha = v.digest(folder / "predictions.parquet")
                pins[f"{h}-{n}-{w}"] = dict(sha256=sha, qlike=np.expm1(e) - e)
                atomic_json(
                    dict(
                        identity=["linkage_v1", h, w, n, 42],
                        status="passed",
                        hashes={"predictions.parquet": sha},
                        rows=f.height,
                    ),
                    folder / "complete.json",
                )

            def fake(
                panel, arm, members, splits, seed, cfg, dest, device, target_slot=False
            ):
                for file in ("weights.pt", "stats.npz"):
                    (dest / file).write_bytes(b"test")
                return panel.targets(splits["test"]) - 0.2, {}

            for s in (42, 43, 44):
                for n in ["B"] if s == 42 else ["B", "MB", "MIK"]:
                    v.execute(prev, "synthetic", p, n, s, fake, "cpu")
    for include in [False, True, True]:
        out = b2.compute(tmp_path, include, pins, "cpu")
        assert pl.read_csv(out / "by_seed.csv").height == (30 if include else 24)
        assert pl.read_csv(out / "paired.csv").height == (36 if include else 24)
        assert pl.read_csv(out / "ranking.csv").height == (10 if include else 8)
    assert len(list((tmp_path / "linkage_b2").rglob("weights.pt"))) == 60
