from __future__ import annotations

from datetime import date
import hashlib
import json
from pathlib import Path
from typing import Iterable
from uuid import uuid4

import polars as pl


def parquet_files(root: Path, pattern: str) -> list[Path]:
    return sorted(root.glob(pattern))


def atomic_parquet(frame: pl.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    frame.write_parquet(temporary, compression="zstd")
    temporary.replace(destination)


def file_fingerprint(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        state = path.stat()
        digest.update(str(path).encode())
        digest.update(f"{state.st_size}:{state.st_mtime_ns}".encode())
    return digest.hexdigest()


def write_manifest(root: Path, *, asset: str, config: dict, inputs: Iterable[Path], rows: int,
                   first_date: str | None = None, last_date: str | None = None, extra: dict | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    inputs = list(inputs)
    payload = {
        "asset": asset,
        "rows": rows,
        "first_date": first_date,
        "last_date": last_date,
        "config": config,
        "input_file_count": len(inputs),
        "input_fingerprint": file_fingerprint(inputs),
    }
    if extra:
        payload.update(extra)
    atomic_json(payload, root / "manifest.json")


def atomic_json(payload: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)


def iso_days(start: date, end: date) -> list[str]:
    # Calendar selection is intentionally delegated to observed_calendar.
    return []
