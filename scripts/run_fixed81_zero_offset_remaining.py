"""Run offset-only fixed81 LSTM sensitivity for windows 1–4, serially."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess


PYTHON = Path(".venv-research/bin/python")
ROOT = Path("artifacts/research_v3_author")


def run(command: list[str], log: Path | None = None) -> None:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = "src"
    print("RUN", " ".join(command), flush=True)
    if log is None:
        subprocess.run(command, check=True, env=env)
    else:
        with log.open("w") as output:
            subprocess.run(command, check=True, env=env, stdout=output, stderr=subprocess.STDOUT)
        print("DONE", log, flush=True)


def main() -> None:
    for window in range(1, 5):
        family = f"causal_clip_offset_window_{window}"
        root = ROOT / family
        if not (root / "offset_manifest.json").exists():
            if root.exists():
                raise FileExistsError(f"partial observation build needs inspection: {root}")
            run([str(PYTHON), "scripts/build_fixed81_zero_offset_pilot.py",
                 "--window-index", str(window)])
        for scheme in ("universal", "augmented"):
            dest = root / "lstm_origin_and_target" / f"scheme={scheme}"
            if (dest / "predictions.parquet").exists():
                print("SKIP complete", dest, flush=True)
                continue
            if dest.exists():
                raise FileExistsError(f"partial training run needs inspection: {dest}")
            run([str(PYTHON), "scripts/train_fixed81_lstm.py",
                 "--config", f"configs/causal_clip_offset_window_{window}_mps.yaml",
                 "--scheme", scheme, "--horizon", "30", "--window-index", str(window),
                 "--sequence-layout", "day", "--execution-batch-size", "2048",
                 "--output-root", str(dest)], root / f"train_{scheme}.log")


if __name__ == "__main__":
    main()
