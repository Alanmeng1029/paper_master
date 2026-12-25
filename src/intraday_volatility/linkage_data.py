"""Next-grid samples on the frozen 81-stock panel. No fitting on validation/test."""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import polars as pl

from .postdefense import BASE, PROJECT, panel, KEYS
from .fixed81_contract import fitting_windows
from .postdefense_cluster import fit_partition, loo_channel
from .industry_core import CHANNELS

CONFIG = PROJECT / "configs/linkage_v1.json"
CFG = json.loads(CONFIG.read_text())
INPUTS = {
    **CHANNELS,
    "K": ["own", "market", "cluster"],
    "IK": ["own", "market", "industry", "cluster"],
    "R": ["own", "market", "residual"],
    "plus": ["own", "inclusive"],
}


@dataclass(frozen=True)
class Arm:
    model: str
    scheme: str
    scope: str = "pool"
    norm: str = "stock"
    loss: str = "qlike"
    layout: str = "block"
    pool: int = 69


ARMS = {
    "L0": Arm("lstm", "B", norm="pool", loss="mse", layout="legacy"),
    "LQ": Arm("lstm", "B", norm="pool", layout="legacy"),
    "LS": Arm("lstm", "B", loss="mse", layout="legacy"),
    "LBlock": Arm("lstm", "B"),
    "MLB": Arm("msa_lstm", "B"),
    "XS": Arm("tree", "A", "single", "raw", "rmse", pool=81),
    "XU": Arm("tree", "A", "pool", "raw", "rmse", pool=81),
    **{
        "L" + s + suffix: Arm("lstm", s, scope, layout="legacy")
        for s in "ABCD"
        for suffix, scope in [("", "pool"), ("i", "sector")]
    },
    **{
        p
        + "Cplus": Arm(
            model, "plus", "sector", layout="legacy" if p == "L" else "block"
        )
        for p, model in [("L", "lstm"), ("G", "gru"), ("M", "msa_gru")]
    },
    "GB": Arm("gru", "B"),
    **{"M" + s: Arm("msa_gru", s) for s in ["B", "D", "K", "IK", "R"]},
}


def canonical(name, h):
    return "LB" if h == 60 and name == "LBlock" else name


def groups(arm, labels):
    if arm.scope == "pool":
        return [np.arange(len(labels))]
    if arm.scope == "single":
        return [np.array([i]) for i in range(len(labels))]
    return [np.flatnonzero(labels == label) for label in sorted(set(labels))]


def split_indices(zero, bins, window, validation=250):
    """Use origin time per fixed81_contract. The last target is known at the next split's first origin."""
    start, end, finish = window
    if not 20 <= start < end - validation < end < finish <= len(zero) // bins:
        raise ValueError("bad window")
    ok = ~(zero[:-1] | zero[1:])
    result = {}
    for name, left, right in [
        ("fit", start, end - validation),
        ("val", end - validation, end),
        ("test", end, finish),
    ]:
        stock, origin = np.nonzero(ok[left * bins : right * bins].T)
        if len(np.unique(stock)) != zero.shape[1]:
            raise ValueError("empty stock split")
        result[name] = np.column_stack([origin + left * bins, stock])
    return result


def residualize(industry, market, fit):
    design = np.column_stack((np.ones(len(market)), market))
    beta, _, rank, _ = np.linalg.lstsq(design[fit], industry[fit], rcond=None)
    if rank != 2:
        raise ValueError("degenerate market")
    return industry - design @ beta, beta


@dataclass
class Panel:
    h: int
    w: int
    keys: pl.DataFrame
    codes: np.ndarray
    labels: np.ndarray
    channels: dict
    splits: dict
    audit: dict

    @property
    def bins(self):
        return 240 // self.h

    def targets(self, idx):
        t, j = idx.T
        return self.channels["own"][t + 1, j]

    def reference(self, idx=None):
        idx = self.splits["test"] if idx is None else idx
        t, j = idx.T
        return (
            self.keys[t]
            .select("trade_date", "session", "time_block")
            .with_columns(
                pl.Series("ts_code", self.codes[j]),
                pl.Series("target_trade_date", self.keys["trade_date"][t + 1]),
                pl.lit(self.w).alias("window"),
                pl.Series("target_log_rv", self.targets(idx)),
            )
            .select(KEYS + ["target_log_rv"])
        )

    def group_splits(self, members):
        return {k: idx[np.isin(idx[:, 1], members)] for k, idx in self.splits.items()}


@lru_cache(maxsize=1)
def raw_panel(h):
    codes = (
        pl.read_parquet(BASE / "reference/fixed_universe/members.parquet")
        .sort("ts_code")["ts_code"]
        .to_list()
    )
    classes = pl.read_csv(BASE / "industry_core_frozen_v1/classification.csv").sort(
        "ts_code"
    )
    calendar = (
        pl.read_parquet(BASE / "reference/trading_calendar.parquet")
        .filter("is_observed_market_day")
        .sort("trade_date")["trade_date"]
        .to_list()
    )
    if (
        len(set(codes)) != 81
        or codes != classes["ts_code"].to_list()
        or len(calendar) != 2101
    ):
        raise ValueError("not the fixed81 input")
    frozen = {"members": {"81": codes}, "calendar": list(map(str, calendar))}
    with TemporaryDirectory() as cache:
        data, keys = panel(Path(cache), h, frozen, build=True)
    if data["zero"].dtype != bool:
        raise ValueError("invalid zero mask")
    return data, keys, classes, list(fitting_windows(len(calendar)))


@lru_cache(maxsize=1)
def get_panel(h, w, pool):
    data, keys, classes, windows = raw_panel(h)
    bins = 240 // h
    indices = (
        np.flatnonzero(classes["industry_core_member"].to_numpy())
        if pool == 69
        else np.arange(81)
    )
    codes = classes["ts_code"].to_numpy()[indices].astype(str)
    labels = classes["industry"].to_numpy()[indices].astype(str)
    if len(codes) != pool or (
        pool == 69
        and (
            len(set(labels)) != 15 or min(np.unique(labels, return_counts=True)[1]) < 2
        )
    ):
        raise ValueError("industry membership mismatch")
    values = data["values"][:, indices]
    market = data["market"]
    channels = dict(own=values, market=np.broadcast_to(market[:, None], values.shape))
    start, end, finish = windows[w]
    fit = np.zeros(len(keys), bool)
    fit[start * bins : (end - 250) * bins] = True
    audit = dict(
        codes=codes.tolist(),
        industries=labels.tolist(),
        window=[start, end, finish],
        fit_end_exclusive=str(keys["trade_date"][(end - 250) * bins]),
    )
    if pool == 69:
        part = fit_partition(values, keys["slot"].to_numpy(), fit)
        cluster, _, fallback = loo_channel(values, part["labels"])
        industry, count, _ = loo_channel(values, labels)
        residual, beta = residualize(industry, market, fit)
        channels.update(
            cluster=cluster,
            industry=industry,
            residual=residual,
            inclusive=(values + industry * count) / (count + 1),
        )
        audit.update(
            labels=part["labels"].tolist(),
            fallback=fallback.tolist(),
            beta=beta.tolist(),
            silhouette=part["silhouette"],
        )
    splits = split_indices(data["zero"][:, indices], bins, windows[w])
    audit["counts"] = {
        k: np.bincount(idx[:, 1], minlength=pool).tolist() for k, idx in splits.items()
    }
    return Panel(h, w, keys, codes, labels, channels, splits, audit)
