from __future__ import annotations

from pathlib import Path
import polars as pl

from .config import Settings
from .io import atomic_parquet, parquet_files, write_manifest


def build_features(settings: Settings, *, panel_root: Path | None = None, output_root: Path | None = None) -> dict[str, int]:
    """Build causal features from either Python or parity-validated Rust panels."""
    panel_root = panel_root or settings.rv_panel
    output_root = output_root or settings.features
    files = parquet_files(panel_root, "year=*/trade_date=*/panel.parquet")
    if not files:
        raise FileNotFoundError("No RV panel found; run `intraday-vol rv` first")
    panel = (pl.scan_parquet(files).filter(pl.col("is_complete_30m"))
        .select("trade_date", "ts_code", "session", "time_block", "log_rv_1m_floor", "rv_1m", "universe_status")
        .collect(engine="streaming").sort(["ts_code", "session", "time_block", "trade_date"]))
    # The market statistic is calculated before joining it back; leave-one-out
    # removes a stock mechanically contributing to its own market feature.
    market = (panel.group_by(["trade_date", "session", "time_block"])
        .agg(pl.len().alias("market_n"), pl.col("log_rv_1m_floor").sum().alias("market_log_rv_sum")))
    daily = (panel.group_by(["ts_code", "trade_date"])
        .agg(pl.col("rv_1m").sum().alias("daily_rv"))
        .sort(["ts_code", "trade_date"])
        .with_columns(pl.when(pl.col("daily_rv") > 0).then(pl.col("daily_rv").log()).otherwise(None).alias("daily_log_rv"))
        .with_columns(
            pl.col("daily_log_rv").shift(1).over("ts_code").alias("own_daily_lag_1"),
            pl.col("daily_log_rv").shift(1).rolling_mean(5).over("ts_code").alias("own_daily_lag_5"),
            pl.col("daily_log_rv").shift(1).rolling_mean(21).over("ts_code").alias("own_daily_lag_21"),
        ))
    features = (panel.join(market, on=["trade_date", "session", "time_block"], how="left")
        .join(daily.select("ts_code", "trade_date", "own_daily_lag_1", "own_daily_lag_5", "own_daily_lag_21"), on=["ts_code", "trade_date"], how="left")
        .with_columns(
            pl.col("log_rv_1m_floor").shift(1).over(["ts_code", "session", "time_block"]).alias("own_same_block_lag_1"),
            pl.col("log_rv_1m_floor").shift(1).rolling_mean(21).over(["ts_code", "session", "time_block"]).alias("seasonality_lag_21"),
            pl.when(pl.col("market_n") > 1).then((pl.col("market_log_rv_sum") - pl.col("log_rv_1m_floor")) / (pl.col("market_n") - 1)).otherwise(None).alias("market_loo_current"),
        )
        .with_columns(pl.col("market_loo_current").shift(1).over(["ts_code", "session", "time_block"]).alias("market_loo_lag_1"))
        .with_columns(pl.col("log_rv_1m_floor").shift(-1).over(["ts_code", "session", "trade_date"]).alias("target_next_block_log_rv"))
        .with_columns(pl.col("time_block").shift(-1).over(["ts_code", "session", "trade_date"]).alias("target_next_block"))
        .filter(pl.col("target_next_block") == pl.col("time_block") + 1)
        .drop("market_log_rv_sum"))
    output = output_root / "features.parquet"
    atomic_parquet(features, output)
    write_manifest(output_root, asset="features_v1", config={"target": "next_complete_30m_log_rv", "market": "leave_one_out", "seasonality_days": 21, "panel_root": str(panel_root)},
                   inputs=files, rows=features.height, first_date=str(features["trade_date"].min()), last_date=str(features["trade_date"].max()))
    return {"rows": features.height, "symbols": features["ts_code"].n_unique()}
