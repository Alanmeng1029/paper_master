"""Run the remaining causal-clipping LSTM windows serially on MPS.

Completed outputs are never overwritten. Run from the repository root.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


PYTHON = Path(".venv-research/bin/python")
ROOT = Path("artifacts/research_v3_author")


def run(args: list[str], log: Path | None = None) -> None:
    print("RUN", " ".join(args), flush=True)
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = "src"
    if log is None:
        subprocess.run(args, check=True, env=env)
    else:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as output:
            subprocess.run(args, check=True, env=env, stdout=output, stderr=subprocess.STDOUT)
        print("DONE", log, flush=True)


def main() -> None:
    if sys.platform != "darwin":
        raise RuntimeError("This experiment requires the local macOS MPS runner")
    for window in range(1, 5):
        root = ROOT / f"causal_clip_window_{window}"
        observed = root / "observations/horizon=30/manifest.json"
        if not observed.exists():
            run([str(PYTHON), "scripts/build_fixed81_causal_clip_pilot.py",
                 "--window-index", str(window)])
        mps = root / "observations_mps/horizon=30/manifest.json"
        if not mps.exists():
            run([str(PYTHON), "scripts/prepare_fixed81_causal_clip_mps.py",
                 "--window-index", str(window)])
        for scheme in ("universal", "augmented"):
            dest = root / "lstm_matched" / f"scheme={scheme}"
            prediction = dest / "predictions.parquet"
            if prediction.exists():
                print("SKIP complete", prediction, flush=True)
                continue
            if dest.exists():
                raise FileExistsError(f"partial result needs inspection: {dest}")
            run([str(PYTHON), "scripts/train_fixed81_lstm.py",
                 "--config", f"configs/causal_clip_window_{window}_mps.yaml",
                 "--scheme", scheme, "--horizon", "30",
                 "--window-index", str(window), "--sequence-layout", "day",
                 "--execution-batch-size", "2048", "--output-root", str(dest)],
                root / f"train_{scheme}.log")


if __name__ == "__main__":
    main()
