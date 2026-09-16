"""Run one frozen Table 4 neural checkpoint without importing Polars.

Keeping PyTorch in a separate process avoids the duplicate OpenMP runtimes
shipped by the local PyTorch and Polars builds on macOS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch


PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from intraday_volatility.fixed81_estimators import author_mlp, paper_lstm


ROOT = PROJECT / "artifacts/research_v3_author"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(model_name: str, scheme: str, window: int, width: int):
    if model_name == "mlp":
        run = ROOT / f"experiments_fixed81_zero_filtered_mps/horizon=60/model=mlp/scheme={scheme}"
    else:
        run = ROOT / f"experiments_fixed81/model=lstm/scheme={scheme}/horizon=60"
    window_root = run / f"window={window}"
    entry = json.loads((window_root / "models.json").read_text())["models"][0]
    hashes = entry["checkpoint_hashes"]
    for relative, expected in hashes.items():
        path = window_root / relative
        if digest(path) != expected:
            raise RuntimeError(f"checkpoint hash mismatch: {path}")
    if entry["feature_columns"] != [f"f_{index:04}" for index in range(width)]:
        raise RuntimeError("checkpoint feature order differs from input")
    weights = next(window_root / relative for relative in hashes if relative.endswith("weights.pt"))
    stats = next(window_root / relative for relative in hashes if relative.endswith("normalization.npz"))
    model = author_mlp(width) if model_name == "mlp" else paper_lstm(
        80, 2 if scheme == "augmented" else 1
    )
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    return model, np.load(stats)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("mlp", "lstm"), required=True)
    parser.add_argument("--scheme", choices=("universal", "augmented"), required=True)
    parser.add_argument("--window", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()
    torch.set_num_threads(max(1, int(os.environ.get("TABLE4_TORCH_THREADS", "4"))))
    width = 160 if args.scheme == "augmented" else 80
    values = np.load(args.input, mmap_mode="r")
    if values.ndim != 2 or values.shape[1] != width:
        raise RuntimeError(f"expected input shape (*, {width}), got {values.shape}")
    model, stats = checkpoint(args.model, args.scheme, args.window, width)
    normalized = ((values - stats["x_mean"]) / np.sqrt(stats["x_variance"])).astype(np.float32)
    batches = []
    with torch.inference_mode():
        for offset in range(0, len(normalized), args.batch_size):
            batch = torch.from_numpy(normalized[offset:offset + args.batch_size])
            batches.append(model(batch).view(-1).numpy().astype(np.float64))
    prediction = np.concatenate(batches) * np.sqrt(stats["y_variance"]) + stats["y_mean"]
    np.save(args.output, prediction)


if __name__ == "__main__":
    main()
