"""Prepare an immutable MPS observation identity for fixed81 causal clipping."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import argparse

import yaml


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--window-index", type=int, default=0)
    args = p.parse_args()
    if not 0 <= args.window_index < 5:
        raise ValueError("window-index must be in 0..4")
    project_name = "causal_clip_pilot_30m" if args.window_index == 0 else f"causal_clip_window_{args.window_index}"
    root = Path("artifacts/research_v3_author") / project_name
    source = root / "observations/horizon=30"
    dest = root / "observations_mps/horizon=30"
    if dest.exists():
        raise FileExistsError(f"refuse to overwrite MPS observation identity: {dest}")
    shutil.copytree(source, dest)
    manifest = json.loads((dest / "manifest.json").read_text())
    if manifest["config"]["zero_flag"] != "same raw ffill zero flags as formal baseline":
        raise ValueError("unexpected causal observation zero policy")
    manifest["source_manifest_sha256"] = sha256(source / "manifest.json")
    manifest["config"]["zero_flag"] = "author_ffill_rv_equals_zero_before_clip_v1"
    manifest["config"]["mps_pilot"] = "per-window training-only RV clipping; flags audited equal to formal baseline"
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    config_path = Path("configs") / ("causal_clip_pilot_mps.yaml" if args.window_index == 0 else
                                     f"causal_clip_window_{args.window_index}_mps.yaml")
    if config_path.exists():
        raise FileExistsError(f"refuse to overwrite pilot configuration: {config_path}")
    cfg = yaml.safe_load(Path("configs/author_v3_mlp_mps.yaml").read_text())
    cfg["fixed_observation_directory"] = f"{project_name}/observations_mps"
    cfg["fixed_experiment_directory"] = f"{project_name}/lstm_matched"
    config_path.write_text(f"# Fixed81 causal-clipping LSTM sensitivity, window {args.window_index}.\n" +
                           yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    hashes = {}
    for source_file in sorted(source.glob("stock=*/observations.parquet")) + [source / "market_observations.parquet"]:
        relative = source_file.relative_to(source)
        copied = dest / relative
        if sha256(source_file) != sha256(copied):
            raise ValueError(f"MPS observation copy mismatch: {relative}")
        hashes[str(relative)] = sha256(copied)
    (root / "mps_input_parity.json").write_text(json.dumps(hashes, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"destination": str(dest), "stock_files": len(hashes) - 1,
                      "config": str(config_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
