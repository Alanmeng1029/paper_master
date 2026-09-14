"""Serially prepare phases B/C after the active 10-minute baseline closes.

This controller stops after the two bounded OLS resource-acceptance trials.
It does not begin full next-day production or any MPS work automatically.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime


ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = ROOT / "artifacts/research_v3_author/production_core_phase_bc_20260914"
OUT.mkdir(parents=True, exist_ok=True)
lock = (OUT / "queue.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONUNBUFFERED="1", POLARS_MAX_THREADS="4",
           OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", VECLIB_MAXIMUM_THREADS="4")
state = {"started_at": datetime.now().astimezone().isoformat(), "pid": os.getpid(), "status": "waiting_phase_a",
         "completed": [], "current": None}


def status() -> None:
    state["updated_at"] = datetime.now().astimezone().isoformat()
    temporary = OUT / "status.tmp"
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(OUT / "status.json")


def wait_for_phase_a() -> None:
    source = ROOT / "artifacts/research_v3_author/production_20260914/status.json"
    while True:
        if source.is_file():
            phase_a = json.loads(source.read_text())
            if phase_a.get("status") == "complete":
                return
            if phase_a.get("status") == "failed":
                raise RuntimeError(f"phase A failed: {phase_a.get('error')}")
            state["waiting_for"] = phase_a.get("current") or phase_a.get("waiting_for")
        status()
        time.sleep(30)


def run(name: str, command: list[str], completed_output: Path | None = None) -> None:
    if completed_output is not None and completed_output.is_file():
        state["completed"].append(f"{name}:already_complete")
        status()
        return
    state["status"] = "running"
    state["current"] = name
    status()
    with (OUT / f"{name}.log").open("a") as log:
        subprocess.run([sys.executable, *command], check=True, env=ENV, stdout=log, stderr=subprocess.STDOUT)
    state["completed"].append(name)
    status()


try:
    wait_for_phase_a()
    run("build_daily_observations", ["-m", "intraday_volatility.cli", "--config", "configs/author_v3.yaml", "author-v3-fixed-daily-observations"], ROOT / "artifacts/research_v3_author/observations_fixed81_daily/manifest.json")
    run("daily_commonality", ["scripts/generate_fixed81_daily_commonality.py"], ROOT / "artifacts/research_v3_author/reports_current/daily_commonality/manifest.json")
    for task, horizon in (("daily2daily", "daily"), ("intraday30m2daily", "30")):
        run(f"build_{task}", ["scripts/build_fixed81_nextday_data.py", "--horizon", horizon], ROOT / f"artifacts/research_v3_author/nextday_fixed81/task={task}/manifest.json")
        trial = OUT / f"trial_{task}_ols_universal"
        run(f"trial_{task}_ols_universal", ["scripts/train_fixed81_nextday_ols.py", "--task", task, "--scheme", "universal", "--max-windows", "1", "--max-stocks", "5", "--output-root", str(trial)], trial / "manifest.json")
        run(f"validate_trial_{task}_ols_universal", ["scripts/validate_fixed81_nextday_ols.py", str(trial)], trial / "validation.json")
    state["status"] = "resource_trials_complete"
    state["current"] = None
    status()
except BaseException as error:
    state["status"] = "failed"
    state["error"] = repr(error)
    status()
    raise
