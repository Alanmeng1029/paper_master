"""Assemble independently completed fixed81 LSTM windows into one candidate."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import polars as pl

from intraday_volatility.fixed81_checkpoint import verify_window
from intraday_volatility.io import atomic_json, atomic_parquet


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_run(window: Path) -> Path:
    for parent in (window.parent, *window.parents):
        candidate = parent / "run.json"
        if candidate.is_file():
            return candidate
    raise ValueError(f"no run.json found above {window}")


def parse_source(value: str) -> tuple[int, Path]:
    index, separator, name = value.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("window source must be INDEX=PATH")
    try:
        window = int(index)
    except ValueError as error:
        raise argparse.ArgumentTypeError("window index must be an integer") from error
    path = Path(name).resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"window directory does not exist: {path}")
    return window, path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-source", action="append", required=True, type=parse_source)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    sources = dict(args.window_source)
    if sorted(sources) != list(range(5)) or len(sources) != len(args.window_source):
        raise ValueError("exactly one source is required for each window 0..4")
    destination = args.output_root.resolve()
    if destination.exists():
        raise ValueError(f"refuse to overwrite assembled candidate: {destination}")

    records: list[dict] = []
    identities: list[dict] = []
    window_specs: list[list[int]] = []
    for index, source in sorted(sources.items()):
        complete = json.loads((source / "complete.json").read_text())
        if complete["window"] != index:
            raise ValueError(f"source window mismatch for {source}")
        verify_window(source, complete["output_hashes"])
        models = json.loads((source / "models.json").read_text())["models"]
        for model in models:
            for relative, expected in model["checkpoint_hashes"].items():
                if digest(source / relative) != expected:
                    raise ValueError(f"checkpoint hash mismatch: {source / relative}")
        run_file = source_run(source)
        identity = json.loads(run_file.read_text())["identity"]
        indices = identity.get("window_indices", list(range(len(identity["windows"]))))
        if len(indices) != len(identity["windows"]) or len(set(indices)) != len(indices):
            raise ValueError(f"invalid source window mapping in {run_file}")
        window_specs.append(identity["windows"][indices.index(index)])
        identities.append(identity)
        execution_batch_size = models[0].get(
            "execution_batch_size", identity.get("execution_batch_size", 1024)
        )
        records.append({
            "window": index,
            "source_window": os.path.relpath(source, Path.cwd()),
            "source_run": os.path.relpath(run_file, Path.cwd()),
            "source_run_hash": digest(run_file),
            "source_identity_hash": hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "execution_batch_size": execution_batch_size,
            "normalized_cache_storage": models[0]["training_audit"].get(
                "normalized_cache_storage", "none"
            ),
            "output_hashes": complete["output_hashes"],
        })

    first = identities[0]
    for identity in identities[1:]:
        for key in (
            "codes",
            "scheme",
            "horizon",
            "epochs",
            "sequence_layout",
            "sequence_length",
            "channels",
        ):
            if identity[key] != first[key]:
                raise ValueError(f"incompatible source identity field: {key}")
    if (
        first["scheme"] not in ("universal", "augmented")
        or first["horizon"] not in (10, 30, 60)
        or len(first["codes"]) != 81
    ):
        raise ValueError("assembler accepts only fixed81 pooled LSTM candidates")

    common_hashes = dict(first["hashes"])
    for identity in identities[1:]:
        common_hashes = {
            name: value
            for name, value in common_hashes.items()
            if identity["hashes"].get(name) == value
        }
    for name, expected in common_hashes.items():
        if not Path(name).is_file() or digest(Path(name)) != expected:
            raise ValueError(f"common source input changed: {name}")
    if not common_hashes:
        raise ValueError("source windows have no common immutable inputs")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}-assemble-", dir=destination.parent))
    try:
        predictions = []
        audits = []
        samples = []
        for index, source in sorted(sources.items()):
            target = temporary / f"window={index}"
            shutil.copytree(source, target)
            complete = json.loads((target / "complete.json").read_text())
            verify_window(target, complete["output_hashes"])
            predictions.append(pl.read_parquet(target / "predictions.parquet"))
            audits.append(complete)
            samples.extend(json.loads((target / "sample_audit.json").read_text()))
        result = pl.concat(predictions).sort(["trade_date", "ts_code", "session", "time_block"])
        keys = ["trade_date", "ts_code", "session", "time_block"]
        if result.height != result.unique(keys).height or result["window"].n_unique() != 5:
            raise ValueError("assembled predictions have duplicate keys or missing windows")
        atomic_parquet(result, temporary / "predictions.parquet")
        atomic_json(audits, temporary / "window_audit.json")
        atomic_json(
            {"zero_rv_policy": "origin-and-target", "splits": samples},
            temporary / "sample_audit.json",
        )
        identity = {
            "hashes": common_hashes,
            "codes": first["codes"],
            "scheme": first["scheme"],
            "horizon": first["horizon"],
            "windows": window_specs,
            "window_indices": list(range(5)),
            "epochs": first["epochs"],
            "execution_batch_size": "mixed"
            if len({row["execution_batch_size"] for row in records}) > 1
            else records[0]["execution_batch_size"],
            "sequence_layout": first["sequence_layout"],
            "sequence_length": first["sequence_length"],
            "channels": first["channels"],
            "device": "mps",
            "cpu_fallback": False,
        }
        manifest = {
            "model": "lstm",
            "scheme": first["scheme"],
            "horizon": first["horizon"],
            "bounded": False,
            "fixed_members": 81,
            "windows": 5,
            "window_indices": list(range(5)),
            "execution_batch_size": identity["execution_batch_size"],
            "execution_batch_size_by_window": {
                str(row["window"]): row["execution_batch_size"] for row in records
            },
            "sequence_layout": identity["sequence_layout"],
            "sequence_length": identity["sequence_length"],
            "channels": identity["channels"],
            "rows": result.height,
            "refit": False,
            "zero_rv_policy": "origin-and-target",
            "author_deviation": True,
            "device": "mps",
            "cpu_fallback": False,
            "total_window_seconds": sum(row["seconds"] for row in audits),
            "peak_rss_bytes": max(row["peak_rss_bytes"] for row in audits),
            "assembled_from_windows": records,
            "assembly_script_hash": digest(Path(__file__)),
            "assembled_at": datetime.now().astimezone().isoformat(),
            "identity": identity,
        }
        atomic_json(manifest, temporary / "manifest.json")
        atomic_json({"status": "complete", "identity": identity}, temporary / "run.json")
        temporary.replace(destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(json.dumps({"output": str(destination), "rows": result.height, "windows": 5}))


if __name__ == "__main__":
    main()
