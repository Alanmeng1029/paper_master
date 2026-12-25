"""One isolated pooled fit, independent checkpoint replay, and P7 diagnostics."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import polars as pl

from .postdefense import BASE, PROJECT, KEYS, CHANNELS, context, stock_features, job_name, digest, read_freeze, verify_hashes
from .fixed81_neural_data import split_for_neural, pack_training_slices
from .io import atomic_json, atomic_parquet, peak_rss_bytes


def checked_predictions(frame, reference=None):
    required = KEYS + ["target_log_rv", "prediction_log_rv"]
    if not frame.height or frame.select(required).null_count().sum_horizontal().item():
        raise ValueError("empty or null predictions")
    result = frame.select(required).sort(KEYS)
    if result.unique(KEYS).height != result.height or not np.isfinite(result.select(required[-2:]).to_numpy()).all():
        raise ValueError("duplicate key or nonfinite prediction")
    if reference is not None and not result.select(KEYS + ["target_log_rv"]).equals(reference.select(KEYS + ["target_log_rv"]).sort(KEYS)):
        raise ValueError("prediction keys or labels differ; intersection forbidden")
    error = result["target_log_rv"].to_numpy() - result["prediction_log_rv"].to_numpy()
    with np.errstate(over="raise", invalid="raise"):
        qlike = np.expm1(error) - error
    return result.with_columns(pl.Series("qlike", qlike), pl.Series("log_mse", error**2))


def load_model(checkpoint, spec, device="cpu"):
    kind = spec["model"]
    if kind in ("ols", "har"):
        return np.load(checkpoint / "coefficients.npy"), None
    if kind == "xgboost":
        import xgboost as xgb
        model = xgb.XGBRegressor()
        model.load_model(checkpoint / "model.json")
        return model, None
    import torch
    from .fixed81_estimators import author_mlp
    from .postdefense_models import sequence_model
    model = author_mlp(spec["width"]) if kind == "mlp" else sequence_model(spec["sequence_length"], spec["channels"], kind)
    model.load_state_dict(torch.load(checkpoint / "weights.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()
    return model, dict(np.load(checkpoint / "normalization.npz"))


def predict(model, stats, x, kind, batch_size=1024):
    if kind in ("ols", "har"):
        return np.column_stack((np.ones(len(x)), x)) @ model
    if kind == "xgboost":
        return model.predict(np.asarray(x, dtype=np.float32)).astype(np.float64)
    import torch
    device = next(model.parameters()).device
    parts = []
    with torch.inference_mode():
        for offset in range(0, len(x), batch_size):
            norm = ((x[offset:offset + batch_size] - stats["x_mean"]) / np.sqrt(stats["x_variance"])).astype(np.float32)
            pred = model(torch.from_numpy(norm).to(device)).view(-1).cpu().numpy().astype(np.float64)
            parts.append(pred * np.sqrt(stats["y_variance"]) + stats["y_mean"])
    return np.concatenate(parts)


def diagnostics(model, stats, x, y, spec):
    """All eligible OOS rows; standardized input ablation is a dependency probe."""
    import torch
    from .postdefense_models import ExtendedLSTM
    if stats is None:
        return None
    device = next(model.parameters()).device
    total, gradient_sum = 0, np.zeros(spec["width"])
    attention_sum, gate_sum = None, None
    perturb = {c: [0., 0.] for c in CHANNELS[spec["scheme"]]}
    modes = {"base": [0., 0.]}
    if isinstance(model, ExtendedLSTM):
        if hasattr(model, "attention_score"):
            modes["uniform_attention"] = [0., 0.]
        if hasattr(model, "grn"):
            modes["bypass_grn"] = [0., 0.]
    def losses(pred, target):
        pred = pred.view(-1).detach().cpu().numpy().astype(float) * np.sqrt(stats["y_variance"]) + stats["y_mean"]
        error = target - pred
        with np.errstate(over="raise", invalid="raise"):
            return [float((np.expm1(error) - error).sum()), float((error**2).sum())]
    with torch.backends.cudnn.flags(enabled=False):
        for offset in range(0, len(x), 512):
            source = x[offset:offset + 512]
            target = y[offset:offset + 512]
            v = torch.tensor((source - stats["x_mean"]) / np.sqrt(stats["x_variance"]), dtype=torch.float32, device=device).requires_grad_(True)
            if isinstance(model, ExtendedLSTM):
                pred, weights, gate = model(v, diagnostics=True)
                if weights is not None:
                    local = weights.detach().sum(0).cpu().numpy().astype(float)
                    attention_sum = local if attention_sum is None else attention_sum + local
                if gate is not None:
                    local = gate.detach().sum(0).cpu().numpy().astype(float)
                    gate_sum = local if gate_sum is None else gate_sum + local
            else:
                pred = model(v)
            grad = torch.autograd.grad(pred.sum(), v)[0].detach().abs().sum(0).cpu().numpy().astype(float)
            gradient_sum += grad
            modes["base"] = np.add(modes["base"], losses(pred, target)).tolist()
            with torch.no_grad():
                for channel_index, name in enumerate(CHANNELS[spec["scheme"]]):
                    changed = v.detach().clone()
                    changed[:, channel_index::len(CHANNELS[spec["scheme"]])] = 0
                    perturb[name] = np.add(perturb[name], losses(model(changed), target)).tolist()
                if "uniform_attention" in modes:
                    modes["uniform_attention"] = np.add(modes["uniform_attention"], losses(model(v, attention_mode="uniform"), target)).tolist()
                if "bypass_grn" in modes:
                    modes["bypass_grn"] = np.add(modes["bypass_grn"], losses(model(v, bypass_grn=True), target)).tolist()
            total += len(source)
    return dict(rows=total, gradient_abs_standardized_mean=(gradient_sum / total).tolist(),
                attention_mean=None if attention_sum is None else (attention_sum / total).tolist(),
                gate_mean=None if gate_sum is None else (gate_sum / total).tolist(),
                perturbation_mean={k: (np.array(v) / total).tolist() for k, v in perturb.items()},
                diagnostic_modes_mean={k: (np.array(v) / total).tolist() for k, v in modes.items()},
                interpretation="OOS predictive dependence, not causal mechanism; gradients in standardized input/output units")


def nonneural_diagnostics(model, x, y, spec, moments):
    def loss(pred):
        error = y - pred
        with np.errstate(over="raise", invalid="raise"):
            return [float((np.expm1(error)-error).mean()), float((error**2).mean())]
    perturb = {}
    # HAR has a special own-now coefficient and per-channel aggregated blocks.
    if spec["model"] == "har":
        per_channel = (spec["width"] - 1) // len(CHANNELS[spec["scheme"]])
        blocks = [[0, *range(1, per_channel + 1)]] + [list(range(1 + i * per_channel, 1 + (i + 1) * per_channel)) for i in range(1, len(CHANNELS[spec["scheme"]]))]
    else:
        blocks = [list(range(i, spec["width"], len(CHANNELS[spec["scheme"]]))) for i in range(len(CHANNELS[spec["scheme"]]))]
    for channel, indices in zip(CHANNELS[spec["scheme"]], blocks, strict=True):
        changed = x.copy(); changed[:, indices] = moments["x_mean"][indices]
        perturb[channel] = loss(predict(model, None, changed, spec["model"]))
    return dict(rows=len(x), perturbation_mean=perturb,
                gradient_abs_raw=None if spec["model"] == "xgboost" else np.abs(model[1:]).tolist(),
                diagnostic_modes_mean={"base": loss(predict(model, None, x, spec["model"]))},
                interpretation="OOS channel replacement at fitting mean; not causal")


def legacy_location(job):
    if os.environ.get("POSTDEFENSE_DISABLE_LEGACY_REUSE", "0") == "1":
        return None
    if job["pool"] != 69 or job["model"] not in ("ols", "lstm") or job["scheme"] not in ("B", "I"):
        return None
    version = "industry_core_frozen_v1" if job["horizon"] == 30 else "industry_core_60m_frozen_v1"
    scheme = "D" if job["scheme"] == "I" else "B"
    path = BASE / version / f"runs/task={job['horizon']}m/model={job['model']}/scheme={scheme}/seed=42/window={job['window']}"
    return path


def train(root, job, resume=False):
    started = time.perf_counter()
    frozen = read_freeze(root)
    cfg = frozen["config"]
    destination = root / "runs" / job_name(job)
    marker = destination / "complete.json"
    identity = dict(job=job, freeze_hash=digest(root / "freeze.json"), input_validation_hash=digest(root / "input_validation.json"))
    if marker.exists():
        meta = json.loads(marker.read_text())
        if not resume or meta["identity"] != identity:
            raise ValueError("resume identity differs or --resume missing")
        verify_hashes({str(destination / p): h for p, h in meta["hashes"].items()})
        print({"status": "reused_verified", "job": job_name(job)}, flush=True)
        return
    if destination.exists() and any(destination.iterdir()) and not resume:
        raise ValueError("partial run exists; explicit --resume required")
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = destination / "checkpoints"
    checkpoint.mkdir(exist_ok=True)
    frozen, codes, keys, channels, zero = context(root, job)
    calendar = [__import__("datetime").date.fromisoformat(d) for d in frozen["calendar"]]
    start, end, finish = frozen["windows"][job["window"]]
    bins = 240 // job["horizon"]
    kind = job["model"]
    seq = 20 if job["horizon"] == 30 else 80
    batch = cfg["mlp_batch"] if kind == "mlp" else cfg["lstm_batch69"] if job["pool"] == 69 else cfg["lstm_batch81"][str(job["horizon"])]
    neural = kind not in ("ols", "har", "xgboost")
    if neural:
        # Do not load PyTorch into sklearn/XGBoost workers on macOS: separate
        # OpenMP runtimes can segfault during tree fitting/checkpoint copying.
        import torch
        from .fixed81_estimators import fit_paper_lstm, fit_author_mlp, require_mps
        from .postdefense_models import sequence_model
        torch.set_num_threads(4)
    device = require_mps() if neural else "cpu"
    audits, row_counts = [], {}
    legacy = legacy_location(job)
    old_pred = None
    if legacy:
        old_marker = json.loads((legacy / "complete.json").read_text())
        verify_hashes({str(legacy / p): h for p, h in old_marker["output_hashes"].items()})
        old_run = json.loads((legacy.parent / "run.json").read_text())["identity"]
        if old_run["training_members"] != codes or old_run["seed"] != 42:
            raise ValueError("legacy training membership or seed differs")
        if kind == "lstm" and (cfg["lstm_epochs"], batch, cfg["patience"], cfg["learning_rate"]) != (100, 1024, 10, .001):
            raise ValueError("legacy LSTM training budget differs")
        old_pred = checked_predictions(pl.read_parquet(legacy / "predictions.parquet"))
    with tempfile.TemporaryDirectory(prefix="postdefense-", dir=root) as temporary:
        tmp = Path(temporary)
        raw_sum, raw_count = None, 0
        for i, code in enumerate(codes):
            frame = stock_features(job, code, i, keys, channels, zero)
            columns = [c for c in frame.columns if c.startswith("f_")]
            if legacy:
                old_scheme = "D" if job["scheme"] == "I" else "B"
                version_root = legacy.parents[5]
                old_feature = version_root / f"features/task={job['horizon']}m/scheme={old_scheme}/stock={code}/rows.parquet"
                if not old_feature.exists():
                    version_root = BASE / ("industry_core_frozen_v1" if job["horizon"] == 30 else "industry_core_60m_frozen_v1")
                    old_feature = version_root / f"features/task={job['horizon']}m/scheme={old_scheme}/stock={code}/rows.parquet"
                old = pl.read_parquet(old_feature)
                invariant = ["trade_date", "target_trade_date", "session", "time_block", "target_log_rv", "sample_eligible"]
                if not frame.select(invariant).equals(old.select(invariant)):
                    raise ValueError("legacy target/grid/eligibility incompatibility")
                np.testing.assert_allclose(frame.select(columns).to_numpy(), old.select(columns).to_numpy(), rtol=1e-12, atol=1e-12)
            parts, rows = split_for_neural(frame, calendar, start, end, finish, bins, cfg["validation_days"])
            audits.extend(rows)
            if not neural:
                for split in ("train", "validation"):
                    part_sum = parts[split].select(pl.col(columns).sum()).to_numpy()[0]
                    raw_sum = part_sum if raw_sum is None else raw_sum + part_sum
                    raw_count += parts[split].height
            for split, part in parts.items():
                part.write_parquet(tmp / f"{code}-{split}.parquet")
            del frame, parts
        width = len(columns)
        sequence_kind = kind in ("lstm", "attention", "grn", "attention_grn")
        spec = {**job, "width": width, "sequence_length": seq if sequence_kind else None, "channels": width // seq if sequence_kind else len(CHANNELS[job["scheme"]]),
                "batch_size": batch, "seed": 42, "feature_columns": columns,
                "training_members": codes, "sequence_layout": ("day" if job["horizon"] == 30 else "block") if sequence_kind else "flat_oldest_first_interleaved"}
        moments = None if neural else dict(x_mean=raw_sum/raw_count)
        if moments is not None:
            np.savez(checkpoint / "diagnostic_moments.npz", **moments)
        if legacy:
            for p in (legacy / "checkpoints/pooled").iterdir():
                shutil.copy2(p, checkpoint / p.name)
            audit = dict(reused_from=str(legacy), feature_parity="all rows, all stocks", training=json.loads((legacy / "models.json").read_text())["training"])
            model, stats = load_model(checkpoint, spec, device)
        elif kind in ("ols", "har"):
            xx, xy = np.zeros((width + 1, width + 1)), np.zeros(width + 1)
            count = 0
            for code in codes:
                for split in ("train", "validation"):
                    f = pl.read_parquet(tmp / f"{code}-{split}.parquet")
                    x = np.column_stack((np.ones(f.height), f.select(columns).to_numpy()))
                    xx += x.T @ x
                    xy += x.T @ f["target_log_rv"].to_numpy()
                    count += len(x)
            rank, condition = int(np.linalg.matrix_rank(xx)), float(np.linalg.cond(xx))
            atomic_json(dict(rank=rank, width=width + 1, condition=condition), destination / "design_audit.json")
            if rank < width + 1:
                raise ValueError("rank-deficient OLS; no Ridge fallback")
            model = np.linalg.solve(xx, xy)
            stats = None
            np.save(checkpoint / "coefficients.npy", model)
            audit = dict(training_rows=count, rank=rank, condition=condition)
        elif kind == "xgboost":
            # Reuse the existing appendix-B selector and train+validation refit.
            sys.path.insert(0, str(PROJECT / "scripts"))
            from train_fixed81_xgboost import fit_one
            # fit_one consumes float32 anyway; cast stock-wise before pooling to
            # avoid simultaneously materializing pooled float64 and float32.
            def tree_rows(code, split):
                return pl.read_parquet(tmp / f"{code}-{split}.parquet", columns=columns + ["target_log_rv"]).select(pl.all().cast(pl.Float32))
            fit_frame = pl.concat([tree_rows(c, "train") for c in codes])
            validation = pl.concat([tree_rows(c, "validation") for c in codes])
            model, audit = fit_one(fit_frame, validation, columns, cfg, 4)
            model.save_model(checkpoint / "model.json")
            stats = None
            del fit_frame, validation
        else:
            x, y = pack_training_slices([tmp / f"{c}-train.parquet" for c in codes], columns, tmp / "train.bin")
            vx, vy = pack_training_slices([tmp / f"{c}-validation.parquet" for c in codes], columns, tmp / "validation.bin")
            def progress(row):
                print(json.dumps(dict(job=job_name(job), **row)), flush=True)
            if kind == "mlp":
                model, xstats, ystats, audit = fit_author_mlp(x, y, vx, vy, seed=42, epochs=cfg["mlp_epochs"], batch_size=batch,
                    patience=cfg["patience"], learning_rate=cfg["learning_rate"], progress=progress, normalized_f32_cache=True)
            else:
                model, xstats, ystats, audit = fit_paper_lstm(x, y, vx, vy, sequence_length=seq, channels=width // seq,
                    seed=42, epochs=cfg["lstm_epochs"], batch_size=batch, patience=cfg["patience"], learning_rate=cfg["learning_rate"],
                    progress=progress, normalization_block_rows=8192, model_factory=lambda s, c: sequence_model(s, c, kind))
            stats = dict(x_mean=xstats.mean, x_variance=xstats.variance, y_mean=ystats.mean, y_variance=ystats.variance)
            np.savez(checkpoint / "normalization.npz", **stats)
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint / "weights.pt")
            audit.update(training_rows=len(y), validation_rows=len(vy), parameter_count=sum(p.numel() for p in model.parameters()), architecture=kind)
            del x, y, vx, vy
        gc.collect()
        restored, loaded_stats = load_model(checkpoint, spec, device)
        predictions, diagnostic_rows = [], []
        maximum_error = 0.
        for code in codes:
            f = pl.read_parquet(tmp / f"{code}-test.parquet")
            x = f.select(columns).to_numpy()
            pred = predict(model, stats, x, kind)
            again = predict(restored, loaded_stats, x, kind)
            np.testing.assert_allclose(pred, again, rtol=1e-6, atol=1e-6)
            maximum_error = max(maximum_error, float(np.abs(pred - again).max()))
            frame = f.select([k for k in KEYS if k != "window"] + ["target_log_rv"]).with_columns(pl.lit(job["window"]).alias("window"), pl.Series("prediction_log_rv", pred))
            predictions.append(frame)
            if neural:
                diag = diagnostics(restored, loaded_stats, x, f["target_log_rv"].to_numpy(), spec)
            else:
                diag = nonneural_diagnostics(restored, x, f["target_log_rv"].to_numpy(), spec, moments)
            diagnostic_rows.append(dict(ts_code=code, **diag))
        frame = checked_predictions(pl.concat(predictions), old_pred)
        if old_pred is not None:
            np.testing.assert_allclose(frame["prediction_log_rv"], old_pred["prediction_log_rv"], rtol=1e-6, atol=1e-6)
        atomic_parquet(frame, destination / "predictions.parquet")
        atomic_json({"spec": spec, "training": audit}, destination / "model.json")
        atomic_json({"splits": audits}, destination / "sample_audit.json")
        if diagnostic_rows:
            atomic_json({"stocks": diagnostic_rows, "task": f"next_{job['horizon']}m", "causal_claim": False}, destination / "diagnostics.json")
    outputs = [p for p in destination.rglob("*") if p.is_file() and p != marker]
    result = dict(identity=identity, rows=frame.height, seconds=time.perf_counter() - started,
                  peak_rss_bytes=peak_rss_bytes(), checkpoint_reload_max_error=maximum_error,
                  reused=bool(legacy), hashes={str(p.relative_to(destination)): digest(p) for p in outputs})
    atomic_json(result, marker)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    job_dict = json.loads(args.job)
    if os.environ.get("POSTDEFENSE_LOW_MEM", "0") == "1" and job_dict["model"] == "xgboost":
        from .memory_tree_worker import train as run_train
    else:
        run_train = train
    run_train(args.root, job_dict, args.resume)
