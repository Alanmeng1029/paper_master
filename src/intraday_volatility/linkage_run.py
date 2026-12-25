"""Incremental linkage study. Run with python -m intraday_volatility.linkage_run."""

import argparse, fcntl, json, platform, time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import polars as pl

from .io import atomic_json, atomic_parquet, peak_rss_bytes, rss_limit_bytes
from .linkage_data import CFG, CONFIG, ARMS, get_panel, groups, canonical
from .postdefense import PROJECT, BASE, digest, verify_hashes, KEYS
from .postdefense_train import checked_predictions

MODULES = [
    "__init__",
    "author_protocol",
    "postdefense",
    "postdefense_cluster",
    "postdefense_train",
    "postdefense_report",
    "fixed81_checkpoint",
    "fixed81_contract",
    "fixed81_neural_data",
    "fixed81_estimators",
    "evaluation",
    "io",
    "industry_core",
    "linkage_run",
    "linkage_data",
    "linkage_neural",
    "linkage_tree",
    "linkage_report",
]
SCRIPTS = [
    "train_fixed81_xgboost",
    "report_fixed81_sample_heterogeneity",
    "report_industry_existing_robustness",
]
SOURCES = [
    CONFIG,
    *[Path(__file__).with_name(m + ".py") for m in MODULES],
    *[PROJECT / "scripts" / (s + ".py") for s in SCRIPTS],
]
MANIFEST = PROJECT / "configs/linkage_inputs.json"


def read(path):
    return json.loads(path.read_text())


def identify():
    return dict(
        version=CFG["version"],
        config=CFG,
        arms={k: asdict(v) for k, v in ARMS.items()},
        python=platform.python_version(),
        runtime={
            s: version(s)
            for s in ("numpy", "torch", "polars", "scikit-learn", "scipy", "xgboost")
        },
    )


def preflight(root):
    identity = identify()
    frozen = root / "freeze.json"
    if not frozen.exists():
        atomic_json(identity, frozen)
    fp = CFG["version"]
    marker = root / "input_check.json"
    if not marker.exists():
        counts = {}
        for h in [30, 60]:
            counts[str(h)] = {}
            for pool in [69, 81]:
                total = 0
                for w in range(5):
                    p = get_panel(h, w, pool)
                    frame = p.reference()
                    if frame.select(KEYS).n_unique() != frame.height:
                        raise ValueError("duplicate test keys")
                    total += frame.height
                    atomic_json(p.audit, root / f"inputs/{h}_{pool}_{w}.json")
                counts[str(h)][str(pool)] = total
        if counts != CFG["expected_rows"]:
            raise ValueError(f"frozen coverage differs: {counts}")
        atomic_json(
            dict(
                freeze=fp,
                counts=counts,
                status="passed",
            ),
            marker,
        )
    audit = read(marker)
    if (
        audit.get("status") != "passed"
        or audit.get("counts") != CFG["expected_rows"]
        or not (root / "inputs").is_dir()
    ):
        raise ValueError("invalid input check")
    return fp


def jobdir(root, h, w, name, seed):
    return root / "runs" / str(h) / name / str(seed) / str(w)


def check_marker(path, identity, required):
    m = read(path / "complete.json")
    if (
        m.get("status") != "passed"
        or m["identity"][1:] != identity[1:]
        or not all((path / k).is_file() for k in required)
    ):
        raise ValueError(f"invalid completion {path}")
    if m["peak_rss"] > rss_limit_bytes(11):
        raise RuntimeError("memory limit exceeded")
    return m


def seal(path, identity, files, **details):
    peak = peak_rss_bytes()
    if peak > rss_limit_bytes(11):
        raise RuntimeError("memory limit exceeded")
    atomic_json(
        dict(
            status="passed",
            identity=identity,
            files=list(files),
            hashes={n: "skipped" for n in files},
            peak_rss=peak,
            **details,
        ),
        path / "complete.json",
    )


def run_arm(root, panel, name, seed, fp, fit, device):
    h, w = panel.h, panel.w
    arm = ARMS[name]
    dest = jobdir(root, h, w, name, seed)
    identity = [fp, h, w, name, seed]
    chunks = groups(arm, panel.labels)
    files = ["predictions.parquet"] + [
        f"g{g}/complete.json" for g in range(len(chunks))
    ]
    required = ["predictions.parquet", "fit.json"] + (
        ["model.ubj"] if arm.model == "tree" else ["weights.pt", "stats.npz"]
    )
    started = time.monotonic()
    complete = (dest / "complete.json").exists()
    if complete:
        check_marker(dest, identity, files)
    parts = []
    for g, members in enumerate(chunks):
        folder = dest / f"g{g}"
        key = identity + [members.tolist()]
        splits = panel.group_splits(members)
        if (folder / "complete.json").exists():
            check_marker(folder, key, required)
            if not complete:
                parts.append(pl.read_parquet(folder / "predictions.parquet"))
            continue
        if complete:
            raise ValueError("missing checkpoint")
        print("fit", identity[1:], "group", g + 1, "/", len(chunks), flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        pred, metadata = fit(panel, arm, members, splits, seed, CFG, folder, device)
        reference = panel.reference(splits["test"])
        scores = checked_predictions(
            reference.with_columns(pl.Series("prediction_log_rv", pred)), reference
        )
        atomic_json(
            dict(members=panel.codes[members].tolist(), **metadata), folder / "fit.json"
        )
        atomic_parquet(scores, folder / "predictions.parquet")
        seal(folder, key, required)
        parts.append(scores)
    if not complete:
        joined = checked_predictions(pl.concat(parts), panel.reference())
        atomic_parquet(joined, dest / "predictions.parquet")
        seal(
            dest,
            identity,
            files,
            rows=joined.height,
            seconds=time.monotonic() - started,
        )
    print("verified" if complete else "completed", identity[1:], flush=True)


def queue(stages, h, seeds):
    names = list(
        dict.fromkeys(canonical(n, h) for stage in stages for n in CFG["stages"][stage])
    )
    return [(n, s) for s in seeds for n in names if ARMS[n].model != "tree" or s == 42]


def run(root, fp, stages, h, seeds, phase):
    jobs = queue(stages, h, seeds)
    if "tree" in stages:
        if len(stages) != 1:
            raise ValueError("run trees in separate process")
        from .linkage_tree import fit

        device = "cpu"
    else:
        import torch
        from .linkage_neural import fit

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for training, no CPU fallback")
        torch.set_num_threads(2)
        device = "cuda"
        print("CUDA", torch.cuda.get_device_name(0), flush=True)
    gate = root / "gates"

    def tag(n, s):
        return gate / f"{h}_{n}_{s}.json"

    if phase == "full":
        for n, s in jobs:
            path = jobdir(root, h, 0, n, s) / "complete.json"
            if (
                not tag(n, s).is_file()
                or read(tag(n, s)).get("status") != "passed"
                or not path.is_file()
            ):
                raise ValueError(f"run pilot for {h} {n} {s} first")
    for w in range(1 if phase == "pilot" else 5):
        for n, s in jobs:
            a = ARMS[n]
            atomic_json(
                dict(status="running", arm=n, h=h, w=w, seed=s), root / "status.json"
            )
            p = get_panel(h, w, a.pool)
            if p.audit != read(root / f"inputs/{h}_{a.pool}_{w}.json"):
                raise ValueError("changed partition or rows")
            run_arm(root, p, n, s, fp, fit, device)
        if w == 0:
            for n, s in jobs:
                dest = jobdir(root, h, 0, n, s)
                checked_predictions(
                    pl.read_parquet(dest / "predictions.parquet"),
                    get_panel(h, 0, ARMS[n].pool).reference(),
                )
                if phase == "pilot":
                    atomic_json(
                        dict(
                            status="passed",
                            freeze=fp,
                        ),
                        tag(n, s),
                    )
    atomic_json(
        dict(status="passed", phase=phase, horizon=h, jobs=jobs), root / "status.json"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=["plan", "init", "pilot", "full", "report", "v2"]
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--v2", type=Path)
    parser.add_argument(
        "--stage", nargs="+", choices=list(CFG["stages"]), default=["loss"]
    )
    parser.add_argument("--horizon", type=int, choices=[30, 60], default=30)
    parser.add_argument(
        "--tune",
        action="store_true",
        help="separate protocol: two validation-selected learning rates per seed",
    )
    parser.add_argument("--three", action="store_true")
    args = parser.parse_args()
    if args.tune:
        CFG["lr_grid"] = [CFG["lr"], 0.0003]
    seeds = CFG["seeds"] if args.three else [42]
    root = args.root.resolve()
    if args.phase == "plan":
        for h in [30, 60]:
            jobs = queue(args.stage, h, seeds)
            print(
                h,
                jobs,
                "first-window fits",
                sum(dict(single=81, sector=15, pool=1)[ARMS[n].scope] for n, _ in jobs),
            )
        return
    if (
        root == BASE
        or BASE in root.parents
        or any(s.startswith("postdefense") for s in root.parts)
    ):
        raise ValueError("use separate linkage output")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fp = preflight(root)
        print("input check passed", fp, flush=True)
        if args.phase == "init":
            return
        if args.phase in ("report", "v2"):
            from .linkage_report import report

            if args.phase == "v2" and not args.v2:
                parser.error("v2 requires --v2")
            report(root, fp, args.v2 if args.phase == "v2" else None)
            return
        try:
            run(root, fp, args.stage, args.horizon, seeds, args.phase)
        except Exception as e:
            atomic_json(
                dict(status="failed", reason=str(e), phase=args.phase),
                root / "status.json",
            )
            raise


if __name__ == "__main__":
    main()
