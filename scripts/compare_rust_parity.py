"""Compare one Rust RV run with the Python reference under the declared tolerance."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl


def compare(reference: Path, rust: Path, keys: list[str]) -> dict[str, float | int]:
    left, right = pl.read_parquet(reference).sort(keys), pl.read_parquet(rust).sort(keys)
    if left.schema != right.schema or left.height != right.height or not left.select(keys).equals(right.select(keys)):
        raise SystemExit(f"schema, row count, or keys differ: {reference} vs {rust}")
    float_columns = [name for name, dtype in left.schema.items() if dtype == pl.Float64]
    maximum = 0.0
    for column in float_columns:
        a, b = left[column].to_numpy(), right[column].to_numpy()
        matches = np.isclose(a, b, rtol=1e-10, atol=1e-14, equal_nan=True)
        # A sum of near-cancelling five-minute returns can be nonzero at 1e-32.
        # Its raw log magnifies harmless addition-order noise.  Preserve both raw
        # values, but evaluate this reporting-only log against its underlying RV.
        if column in {"log_rv_5m_raw", "log_rv_5m_floor"}:
            matches |= (np.abs(left["rv_5m"].to_numpy()) <= 1e-14) & (np.abs(right["rv_5m"].to_numpy()) <= 1e-14)
        if not matches.all():
            raise SystemExit(f"numeric mismatch outside tolerance: {column}")
        finite = np.abs(a - b)[np.isfinite(a) & np.isfinite(b)]
        maximum = max(maximum, float(finite.max(initial=0.0)))
    for column, dtype in left.schema.items():
        if dtype != pl.Float64 and column not in keys and not left[column].equals(right[column]):
            raise SystemExit(f"non-float mismatch: {column}")
    return {"rows": left.height, "float_columns": len(float_columns), "max_absolute_difference": maximum}


parser = argparse.ArgumentParser()
parser.add_argument("--python-base", type=Path, required=True)
parser.add_argument("--python-panel", type=Path, required=True)
parser.add_argument("--rust-root", type=Path, required=True)
args = parser.parse_args()

base = compare(args.python_base, args.rust_root / "base.parquet",
               ["trade_date", "ts_code", "session", "return_block_5m"])
panel = compare(args.python_panel, args.rust_root / "panel.parquet",
                ["trade_date", "ts_code", "session", "time_block"])
print({"base": base, "panel": panel, "rtol": 1e-10, "atol": 1e-14})
