from __future__ import annotations

from pathlib import Path
import polars as pl

from .config import Settings
from .io import atomic_parquet, parquet_files, write_manifest


def build_reference(settings: Settings) -> dict[str, int]:
    ref = settings.source_root / "canonical" / "reference"
    instruments = pl.read_parquet(ref / "instruments.parquet")
    calendar = pl.read_parquet(ref / "observed_calendar.parquet")
    constituent_files = parquet_files(ref / "index_constituents", "year=*/*.parquet")
    members = pl.read_parquet(constituent_files).filter(pl.col("index_code").is_in(settings.indices))
    overlap = (members.group_by("as_of_date", "ts_code").agg(pl.col("index_code").n_unique().alias("index_count"))
        .filter(pl.col("index_count") > 1))
    member_symbols = members.select("ts_code").unique()
    coverage = member_symbols.join(instruments.select("ts_code", "first_observed_date", "last_observed_date"), on="ts_code", how="left")
    missing = coverage.filter(pl.col("first_observed_date").is_null())
    root = settings.reference
    atomic_parquet(instruments, root / "instruments.parquet")
    atomic_parquet(calendar, root / "trading_calendar.parquet")
    atomic_parquet(members, root / "legacy_index_membership.parquet")
    atomic_parquet(overlap, root / "membership_overlap.parquet")
    atomic_parquet(coverage, root / "membership_minute_coverage.parquet")
    atomic_parquet(missing, root / "membership_missing_minute.parquet")
    write_manifest(root, asset="reference_v1", config={"universe_status": settings.universe_status, "indices": settings.indices},
                   inputs=[ref / "instruments.parquet", ref / "observed_calendar.parquet", *constituent_files], rows=members.height,
                   first_date=str(members["as_of_date"].min()), last_date=str(members["as_of_date"].max()),
                   extra={"overlap_rows": overlap.height, "missing_minute_symbols": missing.height})
    return {"membership_rows": members.height, "overlap_rows": overlap.height, "missing_symbols": missing.height}
