"""Bounded parallel launcher for the Rust v3 feature binary.

Feature calculation is wholly in Rust.  This script only schedules independent
stock files and writes the completion manifest used by Python training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from subprocess import run


def fingerprint(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        stat = path.stat()
        digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("--binary", type=Path, required=True)
parser.add_argument("--observations-root", type=Path, required=True)
parser.add_argument("--output-root", type=Path, required=True)
parser.add_argument("--pool", required=True)
parser.add_argument("--horizon", type=int, choices=[10, 30, 60], required=True)
parser.add_argument("--model", choices=["har", "ols", "lasso"], required=True)
parser.add_argument("--scheme", choices=["universal", "augmented"], required=True)
parser.add_argument("--workers", type=int, default=4)
args = parser.parse_args()

inputs = sorted(args.observations_root.glob("stock=*/observations.parquet"))
if not inputs:
    raise SystemExit("no Rust observations found")
output = args.output_root / f"pool={args.pool}" / f"horizon={args.horizon}" / f"model={args.model}" / f"scheme={args.scheme}"
marker = output / "manifest.json"
identity = {
    "implementation": str(args.binary.resolve()),
    "input_fingerprint": fingerprint(inputs),
    "pool": args.pool, "horizon": args.horizon, "model": args.model,
    "scheme": args.scheme, "workers": args.workers,
    "protocol": "author_code_a_share_v1",
}
if marker.exists():
    prior = json.loads(marker.read_text())
    if prior["identity"] != identity:
        raise SystemExit("existing Rust feature identity differs; select a new output root")
    if prior["completed_stocks"] == len(inputs):
        print({"status": "already_complete", "stocks": len(inputs)})
        raise SystemExit(0)


def one(source: Path) -> Path:
    code = source.parent.name.removeprefix("stock=")
    destination = output / f"stock={code}" / "features.parquet"
    if destination.exists():
        return destination
    result = run([str(args.binary), "--input", str(source), "--output", str(destination),
                  "--horizon", str(args.horizon), "--model", args.model, "--scheme", args.scheme],
                 text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{code}: {result.stderr.strip() or result.stdout.strip()}")
    return destination


with ThreadPoolExecutor(max_workers=args.workers) as executor:
    futures = [executor.submit(one, source) for source in inputs]
    completed = []
    for future in as_completed(futures):
        completed.append(future.result())

files = sorted(output.glob("stock=*/features.parquet"))
if len(files) != len(inputs):
    raise SystemExit(f"incomplete output: {len(files)}/{len(inputs)} stocks")
payload = {"identity": identity, "completed_stocks": len(files), "feature_files": len(files),
           "output_fingerprint": fingerprint(files),
           "source": "Rust only; Python schedules processes and trains models", "temporary": True}
marker.parent.mkdir(parents=True, exist_ok=True)
marker.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
print({"stocks": len(files), "feature_files": len(files), "output": str(output)})
