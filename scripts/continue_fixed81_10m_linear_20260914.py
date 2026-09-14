"""Finish and validate the remaining fixed81 10-minute linear matrix.

Waits for an already-running fixed81 producer, then runs HAR and LASSO
serially. Existing complete manifests are reused; every candidate is validated.
The controller deliberately stops before MLP assembly, comparison, and phase B.
"""
from __future__ import annotations

from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = ROOT / "artifacts/research_v3_author/production_10m_linear_20260914"
OUT.mkdir(parents=True, exist_ok=True)
LOCK = (OUT / "queue.lock").open("w")
fcntl.flock(LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
ENV = dict(
    os.environ,
    PYTHONPATH=str(ROOT / "src"),
    PYTHONUNBUFFERED="1",
    POLARS_MAX_THREADS="4",
    OPENBLAS_NUM_THREADS="4",
    OMP_NUM_THREADS="4",
    MKL_NUM_THREADS="4",
    VECLIB_MAXIMUM_THREADS="4",
    RAYON_NUM_THREADS="4",
)
STATE = {
    "started_at": datetime.now().astimezone().isoformat(),
    "pid": os.getpid(),
    "status": "running",
    "completed": [],
    "current": None,
}


def write_status() -> None:
    STATE["updated_at"] = datetime.now().astimezone().isoformat()
    temporary = OUT / "status.tmp"
    temporary.write_text(json.dumps(STATE, indent=2) + "\n")
    temporary.replace(OUT / "status.json")


def active_producers() -> list[str]:
    listing = subprocess.check_output(["ps", "-axo", "pid=,command="], text=True)
    names = ("train_fixed81_linear.py", "train_fixed81_lasso.py", "validate_fixed81_linear.py")
    return [
        row.strip()
        for row in listing.splitlines()
        if "python" in row and "/bin/zsh" not in row and any(name in row for name in names)
        and str(os.getpid()) not in row.split(maxsplit=1)[:1]
    ]


def wait_for_existing() -> None:
    while active := active_producers():
        STATE["status"] = "waiting_existing_experiment"
        STATE["waiting_for"] = active
        write_status()
        time.sleep(30)
    STATE.pop("waiting_for", None)
    STATE["status"] = "running"
    write_status()


def run(name: str, command: list[str]) -> None:
    STATE["current"] = name
    write_status()
    with (OUT / f"{name}.log").open("a") as log:
        subprocess.run([sys.executable, *command], check=True, env=ENV, stdout=log, stderr=subprocess.STDOUT)
    STATE["completed"].append(name)
    write_status()


try:
    wait_for_existing()
    root = Path("artifacts/research_v3_author/experiments_fixed81_zero_filtered/horizon=10")
    for model, schemes in (("ols", ("augmented",)), ("har", ("single", "universal", "augmented")),
                           ("lasso", ("single", "universal"))):
        for scheme in schemes:
            wait_for_existing()
            destination = root / f"model={model}" / f"scheme={scheme}"
            if not (destination / "manifest.json").is_file():
                producer = "linear" if model in ("ols", "har") else "lasso"
                arguments = [f"scripts/train_fixed81_{producer}.py", "--horizon", "10", "--scheme", scheme]
                if producer == "linear":
                    arguments += ["--model", model]
                run(f"train_{model}_{scheme}", arguments)
            run(f"validate_{model}_{scheme}", ["scripts/validate_fixed81_linear.py", str(destination)])
    STATE["status"] = "linear_matrix_complete"
    STATE["current"] = None
    write_status()
except BaseException as error:
    STATE["status"] = "failed"
    STATE["error"] = repr(error)
    write_status()
    raise
