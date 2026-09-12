from __future__ import annotations

from datetime import date
from pathlib import Path
import numpy as np
import polars as pl

from .config import Settings
from .io import atomic_parquet, parquet_files, write_manifest
from .rv import BAR_COLUMNS, _returns


def export_sample(settings: Settings, day: date, symbol: str) -> dict[str, int]:
    files = parquet_files(settings.source_root / "canonical" / "minute", f"year={day:%Y}/month={day:%m}/trade_date={day.isoformat()}/*.parquet")
    if not files:
        raise FileNotFoundError(f"No minute partition for {day}")
    raw = pl.read_parquet(files, columns=BAR_COLUMNS).filter(pl.col("ts_code") == symbol)
    calculated = _returns(raw).with_columns(pl.col("log_return").pow(2).alias("one_minute_return_sq"))
    # Independent scalar NumPy reference is intentionally separate from Polars.
    closes = raw.sort("minute_index")["close"].to_numpy()
    indices = raw.sort("minute_index")["minute_index"].to_numpy()
    reference = np.full(closes.shape, np.nan)
    for i in range(1, len(closes)):
        same_session = (indices[i] <= 120) == (indices[i - 1] <= 120)
        if same_session and indices[i] - indices[i - 1] == 1 and indices[i] not in (121,):
            reference[i] = np.log(closes[i] / closes[i - 1])
    calculated = calculated.with_columns(pl.Series("numpy_log_return_reference", reference))
    delta = calculated.filter(pl.col("log_return").is_not_null()).select((pl.col("log_return") - pl.col("numpy_log_return_reference")).abs().max()).item()
    root = settings.quality / "samples" / f"trade_date={day.isoformat()}"
    atomic_parquet(calculated, root / f"{symbol}.parquet")
    write_manifest(root, asset="quality_sample", config={"rtol": 1e-10, "atol": 1e-14, "symbol": symbol}, inputs=files, rows=calculated.height,
                   first_date=day.isoformat(), last_date=day.isoformat(), extra={"max_abs_error": float(delta or 0.0)})
    return {"rows": calculated.height, "max_abs_error": float(delta or 0.0)}
