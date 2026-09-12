"""Executable interpretation of the checked-out author scripts, not the audit prose."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import yaml
import numpy as np


@dataclass(frozen=True)
class AuthorConfig:
    values: dict
    project: Path

    @property
    def root(self) -> Path:
        return self.path("artifact_root")

    def path(self, key: str) -> Path:
        p = Path(self.values[key])
        return p if p.is_absolute() else self.project / p

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.values, sort_keys=True).encode()).hexdigest()


def load_author_config(path: Path) -> AuthorConfig:
    values = yaml.safe_load(path.read_text())
    if values["preprocessing"] not in ("author_global", "causal_train"):
        raise ValueError("preprocessing must be author_global or causal_train")
    if values["target_policy"] not in ("next_grid_bin", "within_session"):
        raise ValueError("invalid target policy")
    if values["market"] not in ("inclusive_mean_log", "leave_one_out"):
        raise ValueError("invalid market")
    return AuthorConfig(values, path.resolve().parent.parent)


def bins_per_day(horizon: int) -> int:
    if horizon == 240:
        return 1
    if horizon not in (10, 30, 60):
        raise ValueError("A-share horizons: 10, 30, 60, 240 (daily)")
    return 240 // horizon


def har_windows(horizon: int) -> list[int]:
    n = bins_per_day(horizon)
    if n == 1:
        return [2, 5, 10, 20]
    short = {10: [3, 6, 12], 30: [2, 4], 60: [2]}[horizon]
    return short + [n, 5*n, 20*n]


def windows(n_days: int, config: dict, model: str):
    """Author run(): anchored expanding start, except LASSO's rolling 800 days.

    Day ranges refer to origin dates; labels must be observed before the next
    split boundary. The runner applies that purge using target_date.
    """
    initial = int(config["initial_train_days"])
    step = int(config["lasso_update_days"] if model == "lasso" else config["update_days"])
    validation = int(config["validation_days"]) if model in ("mlp", "lstm", "xgboost") else 0
    for end in range(initial, n_days, step):
        start = max(0, end - int(config["lasso_train_days"])) if model == "lasso" else 0
        if end - validation <= start:
            raise ValueError("insufficient initial training history")
        yield {"train_start": start, "train_end": end - validation, "valid_end": end,
               "test_start": end, "test_end": min(n_days, end + step)}


def forward_fill(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=float).copy()
    idx = np.where(np.isfinite(x), np.arange(len(x)), -1)
    np.maximum.accumulate(idx, out=idx)
    valid = idx >= 0
    x[valid] = x[idx[valid]]
    return x


def author_transform(values: np.ndarray, *, clip: bool, quantiles=(.001, .999), fit_mask=None):
    x = forward_fill(values)
    fit = x if fit_mask is None else x[fit_mask]
    fit = fit[np.isfinite(fit)]
    bounds = None
    if clip and fit.size:
        bounds = np.quantile(fit, quantiles)
        x = np.clip(x, *bounds)
    return x, None if bounds is None else bounds.tolist()


def should_clip(model: str, horizon: int) -> bool:
    # hf_hard and hf_lasso clip even daily; hf_linear and hf_dnn only intraday.
    return horizon != 240 or model in ("har", "lasso", "shar", "harq")


def reference_features(own: np.ndarray, market: np.ndarray, returns: np.ndarray,
                       horizon: int, model: str, augmented: bool, lag_days: int = 20):
    """Independent small-fixture NumPy oracle for the native Rust producer.

    Feature flattening follows author preprocess: oldest first, channels
    interleaved. HAR market features omit contemporaneous market_logvol,
    exactly as hf_hard.py does. LASSO has RV + return, no market channel.
    """
    p = lag_days * bins_per_day(horizon)
    if model == "lasso" and augmented:
        raise ValueError("author LASSO does not implement Augmented")
    n = len(own)
    rows = []
    width = None
    for i in range(n):
        if model == "har":
            xs = [own[i]]
            for source, include in ((own, True), (market, augmented)):
                if not include:
                    continue
                for w in har_windows(horizon):
                    xs.append(np.mean(source[i-w+1:i+1]) if i+1 >= w else np.nan)
                if horizon != 240:
                    xs.append(np.mean(source[i-p+1:i+1:bins_per_day(horizon)]) if i+1 >= p else np.nan)
        else:
            channels = [own, returns] if model == "lasso" else ([own, market] if augmented else [own])
            xs = [source[j] if j >= 0 else np.nan for j in range(i-p+1, i+1) for source in channels]
        width = len(xs)
        rows.append(xs)
    return np.asarray(rows, dtype=float).reshape(n, width or 0)
