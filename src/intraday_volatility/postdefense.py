"""Frozen, serial post-defense experiment protocol and CLI orchestration."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import html
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import polars as pl

from .fixed81_contract import fitting_windows
from .io import atomic_json, atomic_parquet, rss_limit_bytes
from .postdefense_cluster import fit_partition, loo_channel, lag_matrix

PROJECT = Path(__file__).resolve().parents[2]
BASE = PROJECT / "artifacts/research_v3_author"
CONFIG = PROJECT / "configs/postdefense_v1.json"
KEYS = ["ts_code", "trade_date", "target_trade_date", "session", "time_block", "window"]
CHANNELS = {"B": ["own", "market"], "I": ["own", "market", "industry"],
            "K": ["own", "market", "cluster"], "IK": ["own", "market", "industry", "cluster"],
            "E": ["own", "market", "repeat_market"], "R": ["own", "market", "random"]}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hashes(hashes):
    for path, expected in hashes.items():
        if not Path(path).is_file() or digest(path) != expected:
            raise ValueError(f"frozen file changed or missing: {path}")


def matrix():
    jobs = {}
    def add(stage, pool, models, schemes, horizons=(30, 60)):
        for h in horizons:
            for m in models:
                for s in schemes:
                    for w in range(5):
                        key = (pool, h, m, s, w)
                        if key not in jobs:
                            jobs[key] = dict(pool=pool, horizon=h, model=m, scheme=s, window=w, stages=[])
                        if stage not in jobs[key]["stages"]:
                            jobs[key]["stages"].append(stage)
    add("P2", 81, ["ols", "lstm"], ["B", "K"])
    add("P1", 69, ["har", "xgboost", "mlp"], ["B", "I"])
    add("P2", 81, ["xgboost", "mlp"], ["B", "K"])
    add("P3", 81, ["lstm"], ["E"])
    add("P3", 81, ["ols", "lstm"], ["R"])
    add("P4", 69, ["ols", "lstm", "xgboost"], ["B", "I", "K", "IK"])
    add("P5", 81, ["attention", "grn", "attention_grn"], ["B", "K"])
    return list(jobs.values())


def job_name(job):
    return f"pool={job['pool']}/horizon={job['horizon']}/model={job['model']}/scheme={job['scheme']}/window={job['window']}"


def source_paths():
    names = ["fixed81_estimators.py", "fixed81_contract.py", "fixed81_neural_data.py", "author_protocol.py", "io.py"]
    return sorted(set([CONFIG, *Path(__file__).parent.glob("postdefense*.py"),
                       *(Path(__file__).parent / n for n in names),
                       PROJECT / "scripts/train_fixed81_xgboost.py",
                       PROJECT / "rust/src/features_v3.rs"]))


def board(root, status, current, **extra):
    state = dict(task_id="postdefense_v1", title="答辩后聚类与Attention/GRN实验", status=status,
                 current=current, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                 scope="P0–P7代码；30分钟首窗；60分钟输入检查；全量未自动启动", **extra)
    atomic_json(state, root / "status.json")
    content = html.escape(json.dumps(state, ensure_ascii=False, indent=2))
    page = '<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="refresh" content="10"><title>答辩后实验看板</title><style>body{font:16px system-ui;background:#f5f7fa;color:#182c46;max-width:1100px;margin:40px auto}pre{white-space:pre-wrap;background:white;padding:24px;border-radius:12px;line-height:1.7}</style><h1>答辩后实验任务看板</h1><pre>' + content + '</pre></html>'
    (root / "task-board.html").write_text(page)


def freeze(root, resume=False):
    cfg = json.loads(CONFIG.read_text())
    codes = pl.read_parquet(BASE / "reference/fixed_universe/members.parquet").sort("ts_code")["ts_code"].to_list()
    all_classified = pl.read_csv(BASE / "industry_core_frozen_v1/classification.csv").sort("ts_code")
    classified = all_classified.filter("industry_core_member")
    core = classified["ts_code"].to_list()
    calendar_file = BASE / "reference/trading_calendar.parquet"
    calendar = pl.read_parquet(calendar_file).filter("is_observed_market_day").sort("trade_date")["trade_date"].to_list()
    if len(codes) != 81 or len(core) != 69 or not set(core) <= set(codes):
        raise ValueError("fixed membership contract failed")
    sources = [*source_paths(), calendar_file, BASE / "reference/fixed_universe/members.parquet",
               BASE / "industry_core_frozen_v1/classification.csv", BASE / "table4_unseen_2021_expanded_60m/members.parquet"]
    for h in cfg["horizons"]:
        obs = BASE / f"observations_fixed81_zero_flags/horizon={h}"
        sources += [obs / "market_observations.parquet", *(obs / f"stock={c}/observations.parquet" for c in codes)]
    payload = dict(config=cfg, members={"81": codes, "69": core}, industries=dict(zip(all_classified["ts_code"].to_list(), all_classified["industry"].to_list())),
                   runtime_versions={name: importlib.metadata.version(name) for name in ("numpy", "polars", "torch", "scikit-learn", "xgboost")},
                   calendar=[str(d) for d in calendar], windows=list(fitting_windows(len(calendar))),
                   hashes={str(p): digest(p) for p in sources}, matrix=matrix(),
                   caveats=["retrospective fixed universe and global clipping inherited",
                            "inductive fit-segment partition, not per-training-origin online clustering",
                            "30m day layout versus 60m block layout is not a pure horizon comparison",
                            "historical test periods previously examined; exploratory research"])
    target = root / "freeze.json"
    if target.exists():
        if not resume or json.loads(target.read_text()) != json.loads(json.dumps(payload)):
            raise ValueError("existing freeze differs or --resume missing; use a new output version")
    else:
        atomic_json(payload, target)
    rows = [{**j, "stages": ",".join(j["stages"]), "job": job_name(j)} for j in matrix()]
    pl.DataFrame(rows).write_csv(root / "experiment_queue.csv")
    board(root, "frozen", "协议与完整队列已冻结", total_window_specs=len(rows), pilot_new_specs=29,
          milestones={"P0": "frozen", "P1-P7": "pending", "full": "not_started"})
    return payload


def read_freeze(root, verify=True):
    frozen = json.loads((root / "freeze.json").read_text())
    if verify:
        verify_hashes(frozen["hashes"])
        for name, version in frozen["runtime_versions"].items():
            if importlib.metadata.version(name) != version:
                raise ValueError(f"frozen runtime package changed: {name}")
    return frozen


def panel(root, horizon, frozen, build=False):
    directory = root / f"inputs/horizon={horizon}"
    data_path, key_path = directory / "panel.npz", directory / "keys.parquet"
    if not data_path.exists():
        if not build:
            raise FileNotFoundError(data_path)
        codes = frozen["members"]["81"]
        source = BASE / f"observations_fixed81_zero_flags/horizon={horizon}"
        market = pl.read_parquet(source / "market_observations.parquet").sort("trade_date", "slot")
        keys = market.select("trade_date", "slot", "session", "time_block")
        bins = 240 // horizon
        if keys.height != len(frozen["calendar"]) * bins or keys.unique().height != keys.height:
            raise ValueError("incomplete market grid")
        if keys["trade_date"].cast(pl.String).to_list() != np.repeat(frozen["calendar"], bins).tolist() or not np.array_equal(keys["slot"], np.tile(np.arange(bins), len(frozen["calendar"]))):
            raise ValueError("calendar or slot mismatch")
        values, flags = [], []
        for code in codes:
            frame = pl.read_parquet(source / f"stock={code}/observations.parquet").sort("trade_date", "slot")
            if not frame.select(keys.columns).equals(keys) or frame["rv_zero_before_clip"].null_count():
                raise ValueError(f"observation grid/zero flags differ: {code}")
            values.append(frame["log_rv"].to_numpy())
            flags.append(frame["rv_zero_before_clip"].to_numpy())
        values = np.column_stack(values)
        if not np.isfinite(values).all() or not np.isfinite(market["market_log_rv"].to_numpy()).all():
            raise ValueError("nonfinite canonical input")
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(data_path, values=values, zero=np.column_stack(flags), market=market["market_log_rv"].to_numpy())
        atomic_parquet(keys, key_path)
    return dict(np.load(data_path)), pl.read_parquet(key_path)


def build_inputs(root):
    from sklearn.metrics import adjusted_rand_score
    frozen = read_freeze(root)
    diagnostic = []
    for h in frozen["config"]["horizons"]:
        data, keys = panel(root, h, frozen, build=True)
        bins = 240 // h
        for pool in [81, 69]:
            codes = frozen["members"][str(pool)]
            indices = [frozen["members"]["81"].index(c) for c in codes]
            values = data["values"][:, indices]
            previous = None
            for w, (start, end, finish) in enumerate(frozen["windows"]):
                dest = root / f"inputs/horizon={h}/pool={pool}/window={w}"
                fit = (np.arange(len(keys)) >= start * bins) & (np.arange(len(keys)) < (end - 250) * bins)
                result = fit_partition(values, keys["slot"].to_numpy(), fit,
                                       frozen["config"]["cluster_candidates"], frozen["config"]["seed"])
                cluster, peers, fallback = loo_channel(values, result["labels"])
                random, _, _ = loo_channel(values, result["random_labels"])
                dest.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest / "partition.npz", **{k: v for k, v in result.items() if isinstance(v, np.ndarray)})
                memberships = pl.DataFrame(dict(ts_code=codes, cluster=result["labels"], random_cluster=result["random_labels"],
                                               peer_count=peers, fallback=fallback, training_scale=result["scales"],
                                               industry=[frozen["industries"].get(c, "excluded_from69") for c in codes]))
                atomic_parquet(memberships, dest / "members.parquet")
                memberships.write_csv(dest / "members.csv")
                memberships.group_by("cluster", "industry").len().sort("cluster", "industry").write_csv(dest / "industry_composition.csv")
                meta = {k: v for k, v in result.items() if not isinstance(v, np.ndarray)}
                meta.update(horizon=h, pool=pool, window=w, fit_start=frozen["calendar"][start],
                            fit_end_exclusive=frozen["calendar"][end - 250], fallback_stocks=int(fallback.sum()),
                            fallback_fraction=float(fallback.mean()), ari_previous=None if previous is None else float(adjusted_rand_score(previous, result["labels"])),
                            temporal_check=True, finite_channels=bool(np.isfinite(cluster).all() and np.isfinite(random).all()))
                previous = result["labels"]
                atomic_json(meta, dest / "audit.json")
                diagnostic.append({k: v for k, v in meta.items() if not isinstance(v, list)})
    paths = [p for p in (root / "inputs").rglob("*") if p.is_file()]
    atomic_json({"status": "passed", "hashes": {str(p): digest(p) for p in paths}}, root / "input_validation.json")
    pl.DataFrame(diagnostic).write_csv(root / "cluster_diagnostics.csv")
    board(root, "inputs_validated", "30/60分钟、81/69股、五窗口聚类与输入已构建", cluster_partitions=len(diagnostic))


def context(root, job):
    frozen = read_freeze(root, verify=False)
    data, keys = panel(root, job["horizon"], frozen)
    codes = frozen["members"][str(job["pool"])]
    indices = [frozen["members"]["81"].index(c) for c in codes]
    values = data["values"][:, indices]
    partition = np.load(root / f"inputs/horizon={job['horizon']}/pool={job['pool']}/window={job['window']}/partition.npz")
    channels = dict(own=values, market=data["market"], repeat_market=data["market"])
    for name, label in [("cluster", "labels"), ("random", "random_labels")]:
        if name in CHANNELS[job["scheme"]]:
            channels[name] = loo_channel(values, partition[label])[0]
    if "industry" in CHANNELS[job["scheme"]]:
        if job["pool"] != 69:
            raise ValueError("industry comparison requires fixed69")
        labels = np.array([frozen["industries"][c] for c in codes])
        channels["industry"] = loo_channel(values, labels)[0]
    return frozen, codes, keys, channels, data["zero"][:, indices]


def stock_features(job, code, index, keys, channels, zero):
    raw = np.column_stack([channels[c][:, index] if channels[c].ndim == 2 else channels[c] for c in CHANNELS[job["scheme"]]])
    x = lag_matrix(raw, job["horizon"], job["model"])
    history = 20 * (240 // job["horizon"])
    origins = np.arange(history - 1, len(keys) - 1)
    frame = keys[origins.tolist()].select("trade_date", "session", "time_block").with_columns(
        pl.lit(code).alias("ts_code"), pl.Series("target_trade_date", keys["trade_date"][origins + 1]),
        pl.Series("target_log_rv", channels["own"][origins + 1, index]),
        pl.Series("sample_eligible", ~(zero[origins, index] | zero[origins + 1, index])))
    return frame.hstack(pl.DataFrame(x, schema=[f"f_{i:04}" for i in range(x.shape[1])]))


def arguments(parser):
    parser.add_argument("--phase", required=True, choices=["freeze", "inputs", "pilot", "full", "report"])
    parser.add_argument("--output-root", type=Path, default=BASE / "postdefense_v1")
    parser.add_argument("--horizon", type=int, choices=[30, 60])
    parser.add_argument("--window", type=int, choices=range(5))
    parser.add_argument("--stage", choices=[f"P{i}" for i in range(8)])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")


def run(args):
    root = args.output_root.resolve()
    if args.phase == "pilot" and (args.horizon not in (None, 30) or args.window not in (None, 0)):
        raise ValueError("pilot is fixed at 30m/window0; other windows require explicit full phase")
    if args.dry_run:
        jobs = select_jobs(args)
        print(json.dumps(dict(phase=args.phase, output=str(root), count=len(jobs), jobs=jobs), ensure_ascii=False))
        return
    root.mkdir(parents=True, exist_ok=True)
    if args.phase == "freeze":
        freeze(root, args.resume)
        return
    frozen = read_freeze(root)
    if args.phase == "inputs":
        existing = root / "input_validation.json"
        if existing.exists():
            if not args.resume:
                raise ValueError("inputs already exist; use --resume to verify without rewriting")
            verify_hashes(json.loads(existing.read_text())["hashes"])
            return
        build_inputs(root)
        return
    if args.phase == "report":
        from .postdefense_report import report
        report(root)
        return
    validate = json.loads((root / "input_validation.json").read_text())
    verify_hashes(validate["hashes"])
    BASE.mkdir(parents=True, exist_ok=True)
    lock = (BASE / "training_mps.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Also honor the historical industry runner's separate lock.
    (BASE / "industry_core_frozen_v1").mkdir(parents=True, exist_ok=True)
    legacy_lock = (BASE / "industry_core_frozen_v1/training.lock").open("a")
    fcntl.flock(legacy_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = select_jobs(args)
    if args.phase == "full":
        gate = json.loads((root / "pilot_gate.json").read_text())
        if gate["status"] != "passed" or gate["freeze_hash"] != digest(root / "freeze.json"):
            raise ValueError("full execution requires matching successful pilot")
    completed = []
    env = dict(os.environ, PYTHONPATH=str(PROJECT / "src"), OPENBLAS_NUM_THREADS="4", POLARS_MAX_THREADS="4", OMP_NUM_THREADS="4")
    rss_limit = rss_limit_bytes(frozen["config"]["rss_limit_gib"])
    for number, job in enumerate(jobs):
        if args.phase == "full" and job["window"] > 0:
            gate_path = root / f"horizon={job['horizon']}_first_window_gate.json"
            if not gate_path.exists():
                first_window_gate(root, job["horizon"])
            gate = json.loads(gate_path.read_text())
            if gate["freeze_hash"] != digest(root / "freeze.json"):
                raise ValueError("first-window gate belongs to another protocol")
            verify_hashes(gate["hashes"])
        name = job_name(job)
        board(root, "running", name, position=number + 1, total=len(jobs), completed=completed, phase=args.phase)
        log = root / "logs" / (name.replace("/", "_") + ".log")
        log.parent.mkdir(exist_ok=True)
        cmd = [sys.executable, "-m", "intraday_volatility.postdefense_train", "--root", str(root), "--job", json.dumps(job)]
        if args.resume:
            cmd.append("--resume")
        with log.open("a") as output:
            result = subprocess.run(cmd, cwd=PROJECT, env=env, stdout=output, stderr=subprocess.STDOUT)
        if result.returncode:
            board(root, "failed", name, log=str(log), exit_code=result.returncode, completed=completed)
            raise RuntimeError(f"training or audit failed: {log}")
        marker = json.loads((root / "runs" / name / "complete.json").read_text())
        if marker["peak_rss_bytes"] > rss_limit:
            board(root, "resource_limit", name, peak_rss_bytes=marker["peak_rss_bytes"])
            raise RuntimeError(f"RSS limit exceeded ({rss_limit} bytes); artifacts retained, queue stopped")
        completed.append(name)
        print(json.dumps(dict(completed=number + 1, total=len(jobs), job=name, seconds=marker["seconds"])), flush=True)
    if (args.stage is None or args.stage == "P6") and os.environ.get("POSTDEFENSE_SKIP_P6", "0") != "1":
        cmd = [sys.executable, "-m", "intraday_volatility.postdefense_unseen", "--root", str(root)]
        if args.phase == "full":
            cmd.append("--full")
        if args.resume:
            cmd.append("--resume")
        subprocess.run(cmd, cwd=PROJECT, env=env, check=True)
    from .postdefense_report import report
    report(root, pilot=(args.phase == "pilot" and args.stage is None and args.window in (None, 0)))
    board(root, "complete", "30分钟首窗结束；全量未启动" if args.phase == "pilot" else "指定全量队列完成", phase=args.phase, completed=completed)


def first_window_gate(root, horizon):
    from .postdefense_train import checked_predictions
    reference, hashes = {}, {}
    rss_limit = rss_limit_bytes()
    for job in [j for j in matrix() if j["horizon"] == horizon and j["window"] == 0]:
        directory = root / "runs" / job_name(job)
        marker = directory / "complete.json"
        meta = json.loads(marker.read_text())
        if meta["identity"]["freeze_hash"] != digest(root / "freeze.json") or meta["peak_rss_bytes"] > rss_limit:
            raise ValueError("first-window identity/resource gate failed")
        verify_hashes({str(directory / p): h for p, h in meta["hashes"].items()})
        f = checked_predictions(pl.read_parquet(directory / "predictions.parquet"), reference.get(job["pool"]))
        reference[job["pool"]] = f
        hashes[str(marker)] = digest(marker)
        hashes.update({str(directory / p): h for p, h in meta["hashes"].items()})
    atomic_json(dict(status="passed", horizon=horizon, freeze_hash=digest(root / "freeze.json"), hashes=hashes),
                root / f"horizon={horizon}_first_window_gate.json")


def select_jobs(args):
    jobs = matrix()
    if args.phase == "pilot":
        jobs = [j for j in jobs if j["horizon"] == 30 and j["window"] == 0]
    if args.horizon is not None:
        jobs = [j for j in jobs if j["horizon"] == args.horizon]
    if args.window is not None:
        jobs = [j for j in jobs if j["window"] == args.window]
    if args.stage:
        jobs = [j for j in jobs if args.stage in j["stages"]]
    # All first-window configurations precede later windows at either horizon.
    return sorted(jobs, key=lambda j: (j["horizon"], j["window"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
