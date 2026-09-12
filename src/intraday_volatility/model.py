from __future__ import annotations

from datetime import date
from pathlib import Path
import numpy as np
import polars as pl
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm

from .config import Settings
from .io import atomic_parquet, write_manifest


OWN = ["own_same_block_lag_1", "own_daily_lag_1", "own_daily_lag_5", "own_daily_lag_21", "seasonality_lag_21"]


def train_har(settings: Settings, train_end: str, test_start: str, test_end: str, *, feature_source: Path | None = None) -> dict[str, int]:
    source = feature_source or settings.features / "features.parquet"
    if not source.exists():
        raise FileNotFoundError("No feature panel found; run `intraday-vol features` first")
    frame = pl.read_parquet(source).filter(pl.col("universe_status") == "unverified_legacy_membership")
    data = frame.drop_nulls(OWN + ["market_loo_lag_1", "target_next_block_log_rv"])
    train_end_day, test_start_day, test_end_day = map(date.fromisoformat, (train_end, test_start, test_end))
    train = data.filter(pl.col("trade_date") <= pl.lit(train_end_day))
    test = data.filter((pl.col("trade_date") >= pl.lit(test_start_day)) & (pl.col("trade_date") <= pl.lit(test_end_day)))
    if not train.height or not test.height:
        raise ValueError("Requested train/test interval has no complete feature rows")
    # The three schemes must be scored on the same stock×time observations.
    # Training remains scheme-specific, but a stock without a viable Single
    # model cannot participate in a Single-vs-pooled loss comparison.
    test_codes = set(test["ts_code"].unique().to_list())
    eligible_codes = [code[0] for code, stock_train in train.group_by("ts_code", maintain_order=True)
                      if stock_train.height >= 50 and code[0] in test_codes]
    evaluation_test = test.filter(pl.col("ts_code").is_in(eligible_codes))
    predictions = []
    universal = LinearRegression().fit(train.select(OWN).to_numpy(), train["target_next_block_log_rv"].to_numpy())
    for name, cols in [("universal", OWN), ("augmented", OWN + ["market_loo_lag_1"])]:
        estimator = universal if name == "universal" else LinearRegression().fit(train.select(cols).to_numpy(), train["target_next_block_log_rv"].to_numpy())
        pred = estimator.predict(evaluation_test.select(cols).to_numpy())
        predictions.append(evaluation_test.select("trade_date", "ts_code", "session", "time_block", "target_next_block_log_rv").with_columns(pl.lit(name).alias("scheme"), pl.Series("prediction", pred)))
    # Single fits one estimator per stock. It is deliberately kept as a transparent
    # baseline; stocks with too few training rows are omitted and reported.
    singles = []
    for code, stock_train in train.group_by("ts_code", maintain_order=True):
        if code[0] not in eligible_codes:
            continue
        stock_test = evaluation_test.filter(pl.col("ts_code") == code[0])
        estimator = LinearRegression().fit(stock_train.select(OWN).to_numpy(), stock_train["target_next_block_log_rv"].to_numpy())
        singles.append(stock_test.select("trade_date", "ts_code", "session", "time_block", "target_next_block_log_rv").with_columns(pl.lit("single").alias("scheme"), pl.Series("prediction", estimator.predict(stock_test.select(OWN).to_numpy()))))
    predictions.extend(singles)
    result = pl.concat(predictions).with_columns(
        (pl.col("target_next_block_log_rv") - pl.col("prediction")).pow(2).alias("log_mse"),
        (pl.col("target_next_block_log_rv").exp() / pl.col("prediction").exp() - (pl.col("target_next_block_log_rv") - pl.col("prediction")) - 1).alias("qlike"),
    )
    root = settings.artifact_root / "experiments" / f"har_{test_start}_{test_end}"
    atomic_parquet(result, root / "predictions.parquet")
    atomic_parquet(result.group_by("scheme").agg(pl.len().alias("n"), pl.col("log_mse").mean(), pl.col("qlike").mean()), root / "summary.parquet")
    daily = result.group_by(["trade_date", "scheme"]).agg(pl.col("log_mse").mean().alias("daily_log_mse"))
    comparisons = []
    for left, right in [("single", "universal"), ("universal", "augmented")]:
        if left not in daily["scheme"].unique().to_list() or right not in daily["scheme"].unique().to_list():
            continue
        pair = (daily.filter(pl.col("scheme").is_in([left, right])).pivot(on="scheme", index="trade_date", values="daily_log_mse")
            .drop_nulls([left, right]))
        if pair.height < 3:
            continue
        difference = (pair[left] - pair[right]).to_numpy()
        fit = sm.OLS(difference, np.ones((len(difference), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(5, len(difference) - 1)})
        comparisons.append({"left": left, "right": right, "n_days": len(difference), "mean_loss_difference": float(fit.params[0]), "hac_t": float(fit.tvalues[0]), "hac_pvalue": float(fit.pvalues[0])})
    atomic_parquet(pl.DataFrame(comparisons, schema={"left": pl.String, "right": pl.String, "n_days": pl.Int64, "mean_loss_difference": pl.Float64, "hac_t": pl.Float64, "hac_pvalue": pl.Float64}), root / "loss_comparison_hac.parquet")
    write_manifest(root, asset="har_baseline", config={"train_end": train_end, "test_start": test_start, "test_end": test_end, "universe_status": "unverified_legacy_membership"}, inputs=[source], rows=result.height)
    return {"prediction_rows": result.height, "single_models": len(singles), "evaluation_symbols": len(eligible_codes)}
