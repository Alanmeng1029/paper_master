"""Check a native-Rust feature panel against the independent Polars reference."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl


KEYS = ["trade_date", "ts_code", "session", "time_block"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--rust", type=Path, required=True)
    args = parser.parse_args()

    reference = pl.read_parquet(args.python)
    native = pl.read_parquet(args.rust)
    columns = [column for column in native.columns if column in reference.columns]
    left = reference.select(columns).sort(KEYS)
    right = native.select(columns).sort(KEYS)
    if left.height != right.height or not left.select(KEYS).equals(right.select(KEYS)):
        raise SystemExit("row count or feature keys differ")

    maximum = 0.0
    for column in columns:
        if column in KEYS:
            continue
        dtype = left.schema[column]
        if dtype.is_float():
            a = left[column].to_numpy()
            b = right[column].to_numpy()
            if not np.isclose(a, b, rtol=1e-10, atol=1e-14, equal_nan=True).all():
                raise SystemExit(f"numeric mismatch outside tolerance: {column}")
            finite = np.abs(a - b)[np.isfinite(a) & np.isfinite(b)]
            maximum = max(maximum, float(finite.max(initial=0.0)))
        elif not left[column].equals(right[column]):
            raise SystemExit(f"non-float mismatch: {column}")
    print({"rows": left.height, "columns": len(columns), "max_absolute_difference": maximum,
           "rtol": 1e-10, "atol": 1e-14})


if __name__ == "__main__":
    main()
