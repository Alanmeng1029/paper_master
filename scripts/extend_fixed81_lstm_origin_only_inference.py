"""Use frozen causal-clip LSTM weights to infer future-zero target keys.

Training and existing predictions remain byte-identical. Only origins with a
nonzero current RV and an excluded zero future RV receive new predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import polars as pl
import torch

from intraday_volatility.fixed81_estimators import paper_lstm


KEYS = ["trade_date", "ts_code", "session", "time_block"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["causal", "offset"], default="causal")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = Path("artifacts/research_v3_author")
    output = root / ("causal_clip_origin_only_inference_30m" if args.variant == "causal" else
                     "causal_clip_offset_origin_only_inference_30m")
    if output.exists():
        raise FileExistsError(f"refuse to overwrite extension: {output}")
    output.mkdir(parents=True)
    codes = pl.read_parquet(root / "reference/fixed_universe/members.parquet")["ts_code"].sort().to_list()
    if len(codes) != 81:
        raise ValueError("fixed81 membership changed")
    binary = Path("rust/target/release/intraday-vol-features-v3-rust")
    hashes: dict[str, str] = {str(binary): sha256(binary)}
    all_counts = []
    for scheme in ("universal", "augmented"):
        combined = []
        for window in range(5):
            if args.variant == "causal":
                family = "causal_clip_pilot_30m" if window == 0 else f"causal_clip_window_{window}"
                run_family = "lstm_matched"
            else:
                family = "causal_clip_offset_pilot_30m" if window == 0 else f"causal_clip_offset_window_{window}"
                run_family = "lstm_origin_and_target"
            source = root / family
            run = source / run_family / f"scheme={scheme}"
            obs = source / "observations_mps/horizon=30"
            old_file = run / "predictions.parquet"
            old = pl.read_parquet(old_file).sort(KEYS)
            if old["window"].unique().to_list() != [window] or old.unique(KEYS).height != old.height:
                raise ValueError(f"old window {window} predictions invalid")
            first, last = old["trade_date"].min(), old["trade_date"].max()
            model_root = run / f"window={window}"
            metadata = json.loads((model_root / "models.json").read_text())["models"]
            if len(metadata) != 1:
                raise ValueError("expected one pooled LSTM")
            definition = metadata[0]
            cols = definition["feature_columns"]
            if definition["stocks"] != codes:
                raise ValueError("checkpoint stock inventory differs from fixed81")
            checkpoint = model_root / "checkpoints/pooled/weights.pt"
            normalization = model_root / "checkpoints/pooled/normalization.npz"
            for path in (old_file, checkpoint, normalization, obs / "market_observations.parquet",
                         obs / "manifest.json"):
                hashes[str(path)] = sha256(path)
            model = paper_lstm(definition["sequence_length"], definition["channels"])
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            model.eval()
            with np.load(normalization) as stats:
                x_mean = stats["x_mean"]
                x_sd = np.sqrt(stats["x_variance"])
                y_mean = float(stats["y_mean"])
                y_sd = float(np.sqrt(stats["y_variance"]))
            if not (np.isfinite(x_sd).all() and (x_sd > 0).all() and y_sd > 0):
                raise ValueError("invalid saved training normalization")
            added = []
            with tempfile.TemporaryDirectory(prefix="origin-only-lstm-features-") as temp:
                feature_path = Path(temp) / "features.parquet"
                for code in codes:
                    source_obs = obs / f"stock={code}/observations.parquet"
                    hashes[str(source_obs)] = sha256(source_obs)
                    subprocess.run([str(binary), "--input", str(source_obs),
                                    "--market-input", str(obs / "market_observations.parquet"),
                                    "--output", str(feature_path), "--horizon", "30", "--model", "mlp",
                                    "--scheme", scheme, "--zero-policy", "origin-only"],
                                   check=True, capture_output=True)
                    frame = pl.read_parquet(feature_path)
                    feature_path.unlink()
                    if sorted(c for c in frame.columns if c.startswith("f_")) != cols:
                        raise ValueError("feature column mismatch")
                    frame = frame.filter(pl.col("trade_date").is_between(first, last) &
                                         pl.col("sample_eligible"))
                    prior = old.filter(pl.col("ts_code") == code).select(KEYS)
                    if prior.join(frame.select(KEYS), on=KEYS, how="anti").height:
                        raise ValueError(f"old keys missing from origin-only feature grid for {code}")
                    fresh = frame.join(prior, on=KEYS, how="anti")
                    if fresh.height == 0:
                        continue
                    values = fresh.select(cols).to_numpy()
                    normalized = np.asarray((values - x_mean) / x_sd, dtype=np.float32)
                    with torch.no_grad():
                        prediction = model(torch.from_numpy(normalized)).view(-1).numpy().astype(np.float64)
                    prediction = prediction * y_sd + y_mean
                    if not np.isfinite(prediction).all():
                        raise ValueError("nonfinite added LSTM prediction")
                    added.append(fresh.select(KEYS + ["target_trade_date", "target_log_rv"])
                                 .with_columns(pl.lit(window).alias("window"),
                                               pl.Series("prediction_log_rv", prediction)))
            new = pl.concat(added).select(old.columns).sort(KEYS) if added else old.head(0)
            full = pl.concat([old, new], how="vertical").sort(KEYS)
            if full.unique(KEYS).height != full.height:
                raise ValueError("duplicate extended predictions")
            all_counts.append({"scheme": scheme, "window": window, "old_keys": old.height,
                               "new_keys": new.height, "full_keys": full.height,
                               "first_test": str(first), "last_test": str(last)})
            combined.append(full)
            print(all_counts[-1], flush=True)
        result = pl.concat(combined).sort(KEYS)
        if result.unique(KEYS).height != result.height:
            raise ValueError("duplicate predictions across windows")
        dest = output / f"scheme={scheme}"
        dest.mkdir()
        result.write_parquet(dest / "predictions.parquet", compression="zstd")
    counts = pl.DataFrame(all_counts)
    if counts.group_by("scheme").agg(pl.col("new_keys").sum())["new_keys"].to_list() != [883, 883]:
        raise ValueError("extended key count differs from raw eligibility audit")
    counts.write_csv(output / "window_counts.csv")
    (output / "manifest.json").write_text(json.dumps({
        "script_sha256": sha256(Path(__file__)), "inputs_sha256": hashes,
        "variant": args.variant,
        "policy": "origin-only inference with frozen origin-and-target training",
        "added_keys_per_scheme": 883, "output_sha256": {
            scheme: sha256(output / f"scheme={scheme}/predictions.parquet")
            for scheme in ("universal", "augmented")},
    }, ensure_ascii=False, indent=2) + "\n")
    print({"output": str(output), "new_keys_per_scheme": 883}, flush=True)


if __name__ == "__main__":
    main()
