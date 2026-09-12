"""Walk-forward estimators for the author-code protocol.

This module deliberately consumes the compact per-stock v3 observations.  It
does not materialise a 480-column parquet for every stock: feature matrices are
formed for one rolling fit at a time, which keeps the production memory bound
independent of the number of historical days.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from typing import Iterable

import numpy as np
import polars as pl
from sklearn.linear_model import Lasso, LinearRegression

from .author_protocol import AuthorConfig, reference_features, windows
from .io import atomic_json, atomic_parquet, file_fingerprint


@dataclass
class StockPanel:
    code: str
    day: np.ndarray
    day_index: np.ndarray
    member: np.ndarray
    observed: np.ndarray
    own: np.ndarray
    market: np.ndarray
    returns: np.ndarray

    def features(self, horizon: int, model: str, augmented: bool) -> np.ndarray:
        return reference_features(self.own, self.market, self.returns, horizon, model, augmented)

    def target(self) -> tuple[np.ndarray, np.ndarray]:
        """The author shift(-1) target: it may cross lunch and trading days.

        Missing source bins are never invented as labels even though author
        preprocessing forward-fills predictors.
        """
        target = np.full(self.own.size, np.nan)
        target_day = np.full(self.own.size, -1, dtype=int)
        target[:-1] = np.where(self.observed[1:], self.own[1:], np.nan)
        target_day[:-1] = np.where(self.observed[1:], self.day_index[1:], -1)
        return target, target_day


def _load_panels(root: Path) -> list[StockPanel]:
    panels = []
    for path in sorted(root.glob("stock=*/observations.parquet")):
        frame = pl.read_parquet(path).sort(["trade_date", "slot"])
        if frame.height and not np.array_equal(frame["slot"].to_numpy(), np.tile(np.arange(frame["slot"].max() + 1), frame.height // (frame["slot"].max() + 1))):
            raise ValueError(f"non-contiguous slot grid: {path}")
        unique_days = {d: i for i, d in enumerate(frame["trade_date"].unique(maintain_order=True).to_list())}
        panels.append(StockPanel(
            code=path.parent.name.removeprefix("stock="), day=frame["trade_date"].to_numpy(),
            day_index=np.asarray([unique_days[d] for d in frame["trade_date"].to_list()]),
            member=frame["is_member"].to_numpy(), observed=frame["is_observed"].to_numpy(),
            own=frame["log_rv"].to_numpy(), market=frame["market_log_rv"].to_numpy(),
            returns=frame["return"].to_numpy(),
        ))
    if not panels:
        raise FileNotFoundError(f"no prepared observations below {root}")
    return panels


def _fit_predict(model: str, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, cfg: dict) -> np.ndarray:
    if model in ("ols", "har"):
        return LinearRegression().fit(x_train, y_train).predict(x_test)
    if model == "lasso":
        return Lasso(alpha=float(cfg["lasso_alpha"]), tol=float(cfg["lasso_tol"]), max_iter=int(cfg["lasso_max_iter"])).fit(x_train, y_train).predict(x_test)
    raise NotImplementedError(f"{model} requires the neural/supplement runner; no author-code claim is made")


def _valid(panel: StockPanel, x: np.ndarray, target: np.ndarray, target_day: np.ndarray) -> np.ndarray:
    return panel.observed & np.isfinite(target) & (target_day >= 0) & np.isfinite(x).all(axis=1)


def _append_prediction(out: list[pl.DataFrame], panel: StockPanel, positions: np.ndarray, target: np.ndarray,
                       prediction: np.ndarray, *, pool: str, horizon: int, model: str, scheme: str, window: int) -> None:
    if not positions.size:
        return
    out.append(pl.DataFrame({
        "trade_date": panel.day[positions], "ts_code": [panel.code] * positions.size,
        "pool": [pool] * positions.size, "horizon_minutes": [horizon] * positions.size,
        "model": [model] * positions.size, "scheme": [scheme] * positions.size,
        "window": [window] * positions.size, "target_log_rv": target[positions],
        "prediction_log_rv": prediction,
    }))


def run_author_experiment(config: AuthorConfig, *, pool: str, horizon: int, model: str, scheme: str) -> dict:
    """Run one protocol-labelled walk-forward experiment.

    LASSO follows the author's 800-day rolling update.  OLS/HAR use the fixed
    origin expanding window.  The test mask uses current pool eligibility,
    while the fitted history intentionally retains pre-entry observations.
    """
    if scheme not in ("single", "universal", "augmented"):
        raise ValueError("scheme must be single, universal or augmented")
    if model == "lasso" and scheme == "augmented":
        raise ValueError("author LASSO has no augmented market implementation")
    prepared = config.root / "prepared" / f"pool={pool}" / f"horizon={horizon}" / f"model={model}"
    manifest = prepared / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(f"prepare observations first: {prepared}")
    data_identity = json.loads(manifest.read_text())["identity"]
    panels = _load_panels(prepared)
    day_count = len(np.unique(panels[0].day_index))
    for p in panels[1:]:
        if len(np.unique(p.day_index)) != day_count:
            raise ValueError("all stock observation grids must share the calendar")
    augmented = scheme == "augmented"
    fitted = [(p, p.features(horizon, model, augmented), *p.target()) for p in panels]
    predictions: list[pl.DataFrame] = []
    for window_id, split in enumerate(windows(day_count, config.values, model)):
        train_lo, train_hi, test_lo, test_hi = split["train_start"], split["train_end"], split["test_start"], split["test_end"]
        rows = []
        for p, x, y, target_day in fitted:
            ok = _valid(p, x, y, target_day)
            # A stock that is ever in the requested pool may contribute its
            # pre-entry history; a stock never admitted to that pool may not.
            eligible_history = bool(p.member.any())
            rows.append((p, x, y, (ok & eligible_history & (p.day_index >= train_lo) & (p.day_index < train_hi) & (target_day < test_lo)),
                         (ok & p.member & (p.day_index >= test_lo) & (p.day_index < test_hi))))
        if scheme in ("universal", "augmented"):
            tx = np.vstack([x[train] for _, x, _, train, _ in rows if train.any()])
            ty = np.concatenate([y[train] for _, _, y, train, _ in rows if train.any()])
            if not tx.size:
                continue
            if model in ("ols", "har"):
                estimator = LinearRegression().fit(tx, ty)
            else:
                estimator = Lasso(alpha=float(config.values["lasso_alpha"]), tol=float(config.values["lasso_tol"]), max_iter=int(config.values["lasso_max_iter"])).fit(tx, ty)
            for p, x, y, _, test in rows:
                pos = np.flatnonzero(test)
                if pos.size:
                    _append_prediction(predictions, p, pos, y, estimator.predict(x[pos]), pool=pool, horizon=horizon, model=model, scheme=scheme, window=window_id)
        else:
            for p, x, y, train, test in rows:
                pos = np.flatnonzero(test)
                if train.sum() < x.shape[1] + 2 or not pos.size:
                    continue
                _append_prediction(predictions, p, pos, y, _fit_predict(model, x[train], y[train], x[pos], config.values), pool=pool, horizon=horizon, model=model, scheme=scheme, window=window_id)
    if not predictions:
        raise ValueError("no predictions: history is shorter than the configured initial window")
    result = pl.concat(predictions).sort(["trade_date", "ts_code", "window"])
    identity = {"config": config.fingerprint, "prepared": data_identity, "pool": pool, "horizon": horizon,
                "model": model, "scheme": scheme, "code": file_fingerprint([Path(__file__)])}
    destination = config.root / "experiments" / f"pool={pool}" / f"horizon={horizon}" / f"model={model}" / f"scheme={scheme}"
    marker = destination / "manifest.json"
    if marker.exists() and json.loads(marker.read_text())["identity"] != identity:
        raise ValueError("experiment identity changed; choose a fresh author-v3 artifact root")
    atomic_parquet(result, destination / "predictions.parquet")
    atomic_json({"identity": identity, "rows": result.height, "symbols": result["ts_code"].n_unique(),
                 "preprocessing": config.values["preprocessing"], "retrospective_clipping": config.values["preprocessing"] == "author_global"}, marker)
    return {"prediction_rows": result.height, "symbols": result["ts_code"].n_unique(), "windows": result["window"].n_unique()}
