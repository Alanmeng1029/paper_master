"""Fixed 160-fit supplement. Read v1 forecasts only, never launch a v1 job."""

import argparse
import fcntl
import hashlib
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from .io import atomic_json, atomic_parquet, peak_rss_bytes, rss_limit_bytes
from .linkage_data import ARMS, CFG, get_panel
from .linkage_run import MANIFEST, SOURCES, identify, jobdir, read
from .postdefense import BASE, PROJECT, digest, verify_hashes
from .postdefense_train import checked_predictions

CONFIG = PROJECT / "configs/linkage_v2.json"
V2 = read(CONFIG)
FROZEN = PROJECT / "configs/linkage_v2_baselines.json"
CODE = [
    *SOURCES,
    CONFIG,
    MANIFEST,
    FROZEN,
    Path(__file__),
    Path(__file__).with_name("linkage_v2_report.py"),
]
FILES = ("fit.json", "weights.pt", "stats.npz", "predictions.parquet")
CORE_STAGES = ("bridge", "slot", "lstm")
LEGACY = "cb77c7aa5763a93ff14b1d61192e7419518fe39ab35bce6b880e6086679b4ace"


def spec(name):
    if name == "B":
        return replace(ARMS["MCplus"], scope="pool")
    return ARMS[name.removesuffix("_slot")]


def plan():
    jobs = [
        (stage, h, w, n, s)
        for stage, names, seeds in V2["stages"]
        for h in V2["horizons"]
        for w in V2["windows"]
        for s in seeds
        for n in names
    ]
    if len(jobs) != 160 or len({j[1:] for j in jobs}) != 160:
        raise ValueError("expected exactly 160 distinct jobs")
    for _, _, _, name, seed in jobs:
        arm = spec(name)
        if (
            arm.pool != 69
            or arm.scope != "pool"
            or (seed == 42 and name in V2["reuse42"])
        ):
            raise ValueError(name)
    return jobs


def verify_baseline(folder, p, name, pin):
    marker = read(folder / "complete.json")
    path = folder / "predictions.parquet"
    version, *ids = marker["identity"]
    actual = digest(path)
    if (
        version not in ("linkage_v1", LEGACY)
        or ids != [p.h, p.w, name, 42]
        or marker["status"] != "passed"
        or actual != pin["sha256"]
        or marker["hashes"][path.name] not in ("skipped", actual)
    ):
        raise ValueError(f"wrong v1 checkpoint {folder}")
    frame = checked_predictions(pl.read_parquet(path), p.reference())
    loss = frame.group_by("ts_code").agg(pl.col("qlike").mean())["qlike"].mean()
    if marker["rows"] != frame.height or not np.isclose(
        loss, pin["qlike"], atol=1e-10, rtol=0
    ):
        raise ValueError(f"changed v1 loss or coverage {folder}")
    return frame, dict(version=version, sha256=actual, qlike=loss, rows=frame.height)


def preflight(old, root):
    manifest = read(MANIFEST)
    if manifest["bundle_sha256"] != CFG["input_sha256"]:
        raise ValueError("wrong input manifest")
    verify_hashes({BASE / f["path"]: f["sha256"] for f in manifest["files"]})
    hashes = {str(f.relative_to(PROJECT)): digest(f) for f in CODE}
    fp = hashlib.sha256("".join(hashes.values()).encode()).hexdigest()
    freeze = root / "freeze.json"
    if freeze.exists() and read(freeze)["fingerprint"] != fp:
        raise ValueError("v2 code or inputs changed since first run")
    if not freeze.exists() and (root / "runs").exists():
        raise ValueError("missing v2 freeze")
    pins = read(FROZEN)
    audit = []
    for h in V2["horizons"]:
        count = 0
        for w in V2["windows"]:
            p = get_panel(h, w, 69)
            count += len(p.splits["test"])
            previous = read(old / f"inputs/{h}_69_{w}.json")
            for key in (
                "codes",
                "industries",
                "window",
                "fit_end_exclusive",
                "labels",
                "fallback",
                "counts",
            ):
                if p.audit[key] != previous[key]:
                    raise ValueError(f"v1 split or partition changed: {h} {w} {key}")
            atomic_json(p.audit, root / f"inputs/{h}_69_{w}.json")
            for name in V2["reuse42"]:
                _, row = verify_baseline(
                    jobdir(old, h, w, name, 42), p, name, pins[f"{h}-{name}-{w}"]
                )
                audit.append(dict(horizon=h, window=w, arm=name, **row))
            print("v1 verified", h, w, len(audit), "/ 70", flush=True)
        if count != CFG["expected_rows"][str(h)]["69"]:
            raise ValueError("wrong test population")
    if len(audit) != 70:
        raise ValueError("incomplete v1")
    if not freeze.exists():
        atomic_json(
            dict(
                version=V2["version"],
                fingerprint=fp,
                hashes=hashes,
                design=V2,
                base=identify(),
            ),
            freeze,
        )
    atomic_json(audit, root / "v1_audit.json")
    return fp


def verify_new(dest, key, p):
    m = read(dest / "complete.json")
    if (
        m["identity"] != key
        or m["status"] != "passed"
        or set(m["hashes"]) != set(FILES)
    ):
        raise ValueError(f"invalid checkpoint {dest}")
    verify_hashes({dest / n: m["hashes"][n] for n in FILES})
    return checked_predictions(
        pl.read_parquet(dest / "predictions.parquet"), p.reference()
    )


def execute(root, fp, p, name, seed, fit, device):
    dest = jobdir(root, p.h, p.w, name, seed)
    key = [fp, p.h, p.w, name, seed]
    if (dest / "complete.json").exists():
        verify_new(dest, key, p)
        return "verified"
    start = time.monotonic()
    dest.mkdir(parents=True, exist_ok=True)
    pred, info = fit(
        p,
        spec(name),
        np.arange(len(p.codes)),
        p.splits,
        seed,
        CFG,
        dest,
        device,
        target_slot=name.endswith("_slot"),
    )
    ref = p.reference()
    frame = checked_predictions(
        ref.with_columns(pl.Series("prediction_log_rv", pred)), ref
    )
    atomic_parquet(frame, dest / "predictions.parquet")
    atomic_json(dict(identity=key, members=p.codes.tolist(), **info), dest / "fit.json")
    peak = peak_rss_bytes()
    if peak > rss_limit_bytes(11):
        raise RuntimeError("memory limit exceeded")
    hashes = {n: digest(dest / n) for n in FILES}
    atomic_json(
        dict(
            status="passed",
            identity=key,
            hashes=hashes,
            rows=frame.height,
            seconds=time.monotonic() - start,
            peak_rss=peak,
        ),
        dest / "complete.json",
    )
    verify_new(dest, key, p)
    return "trained"


def run(base, mode):
    old = base / "linkage_v1"
    root = base / "linkage_v2"
    if not (old / "runs").is_dir() or root.resolve() == old.resolve():
        raise ValueError(f"check Drive directories: {base}")
    jobs = plan()
    selected = [j for j in jobs if j[0] in CORE_STAGES] if mode == "core" else jobs
    root.mkdir(exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = root / "status.json"
        progress = dict(
            mode=mode, total=len(selected), planned_total=len(jobs), verified=0
        )

        def update(state, **kw):
            atomic_json(dict(progress, status=state, **kw), status)

        try:
            update("checking")
            fp = preflight(old, root)
            pl.DataFrame(
                jobs, schema=["stage", "horizon", "window", "arm", "seed"], orient="row"
            ).write_csv(root / "plan.csv")
            if mode == "check":
                update("inputs_passed")
                return
            from .linkage_v2_report import report

            if mode in ("core", "all"):
                import torch
                from .linkage_neural import fit

                if not torch.cuda.is_available():
                    raise RuntimeError("请选择 Colab GPU 运行时")
                torch.set_num_threads(2)
                progress["gpu"] = torch.cuda.get_device_name(0)
                stage_dirty = False
                completed_stages = []
                for i, (stage, h, w, name, seed) in enumerate(selected, 1):
                    progress["current"] = [stage, h, w, name, seed]
                    update("running")
                    print(f"[{i}/{len(selected)}]", progress["current"], flush=True)
                    p = get_panel(h, w, 69)
                    result = execute(root, fp, p, name, seed, fit, "cuda")
                    if result == "trained":
                        stage_dirty = True
                    progress["verified"] = i
                    update("running", last=result)
                    print(result, i, "/", len(selected), flush=True)
                    if i == len(selected) or selected[i][0] != stage:
                        completed_stages.append(stage)
                        progress["completed_stages"] = list(completed_stages)
                        if i < len(selected) and (
                            stage_dirty or not (root / "reports.zip").is_file()
                        ):
                            update("reporting", stage=stage)
                            report(old, root, fp, jobs)
                            stage_dirty = False
                            update("running", last=result)
            update("reporting")
            count = report(old, root, fp, jobs)
            progress["verified"] = count
            if mode == "all" and count != 160:
                raise ValueError("partial run")
            if mode == "core" and count < len(selected):
                raise ValueError("partial core run")
            update(
                "all_passed"
                if count == 160
                else "core_passed"
                if mode == "core" and count >= len(selected)
                else "partial"
            )
        except Exception as exc:
            update("failed", error=str(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["core", "all", "check", "report"])
    parser.add_argument("--base", type=Path, required=True)
    args = parser.parse_args()
    run(args.base.resolve(), args.mode)
