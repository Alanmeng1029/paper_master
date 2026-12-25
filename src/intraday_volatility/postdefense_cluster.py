"""Training-only co-movement partitions and leave-one-out historical channels.

The fitted partition is inductive within the fitting sample, not an online
partition at each training row. Validation/test observations never enter fit.
"""
from __future__ import annotations

import numpy as np


def fit_partition(values, slots, fit_rows, candidates=(4, 8, 12), seed=42):
    # Keep sklearn/OpenMP out of the MPS training/checkpoint worker process.
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    values = np.asarray(values, dtype=np.float64)
    slots = np.asarray(slots)
    fit_rows = np.asarray(fit_rows, dtype=bool)
    if values.ndim != 2 or values.shape[0] != len(slots) or len(fit_rows) != len(slots):
        raise ValueError("expected common time x stock grid")
    train = values[fit_rows]
    if len(train) < 2 or not np.isfinite(train).all():
        raise ValueError("nonfinite or empty clustering fit sample")
    slot_ids = np.unique(slots)
    means = np.stack([train[slots[fit_rows] == s].mean(axis=0) for s in slot_ids])
    if not np.isfinite(means).all():
        raise ValueError("missing fitting slot")
    residual = train - means[np.searchsorted(slot_ids, slots[fit_rows])]
    scale = residual.std(axis=0, ddof=0)
    regular = scale > 1e-12
    regular_indices = np.flatnonzero(regular)
    standardized = residual[:, regular] / scale[regular]
    if len(regular_indices) < 3:
        raise ValueError("fewer than three nonconstant stocks for clustering")
    correlation = np.corrcoef(standardized.T)
    distance = np.sqrt(2 * np.maximum(0, 1 - np.clip(correlation, -1, 1)))
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0)
    trials = []
    for k in candidates:
        if not 2 <= k < len(regular_indices):
            continue
        labels = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average").fit_predict(distance)
        score = float(silhouette_score(distance, labels, metric="precomputed"))
        trials.append((score, int(k), labels))
    if not trials:
        raise ValueError("no valid predeclared cluster count")
    score, chosen, selected = sorted(trials, key=lambda row: (-row[0], row[1]))[0]
    # Canonical numbering follows first stock index, never an economic ordering.
    groups = sorted([regular_indices[selected == g].tolist() for g in np.unique(selected)], key=lambda g: g[0])
    groups += [[i] for i in np.flatnonzero(~regular)]
    groups.sort(key=lambda g: g[0])
    labels = np.empty(values.shape[1], dtype=np.int64)
    for group_id, group in enumerate(groups):
        labels[group] = group_id
    permutation = np.random.default_rng(seed).permutation(values.shape[1])
    random_labels = np.empty_like(labels)
    offset = 0
    for group_id, group in enumerate(groups):
        random_labels[permutation[offset:offset + len(group)]] = group_id
        offset += len(group)
    return dict(labels=labels, random_labels=random_labels, slot_ids=slot_ids,
                slot_means=means, scales=scale, regular=regular,
                nominal_k=chosen, actual_k=len(groups), silhouette=score,
                candidates=[dict(k=k, silhouette=s) for s, k, _ in trials],
                fitting_rows=int(fit_rows.sum()), group_sizes=[len(g) for g in groups])


def loo_channel(values, labels):
    """Singletons use all other members of this pool, never include self."""
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels)
    if values.ndim != 2 or values.shape[1] != len(labels) or len(labels) < 2:
        raise ValueError("invalid LOO dimensions")
    if not np.isfinite(values).all():
        raise ValueError("nonfinite channel source; dropping peers is forbidden")
    result = np.empty_like(values)
    peers = np.empty(len(labels), dtype=int)
    fallback = np.zeros(len(labels), dtype=bool)
    for g in np.unique(labels):
        members = np.flatnonzero(labels == g)
        if len(members) == 1:
            i = members[0]
            result[:, i] = (values.sum(axis=1) - values[:, i]) / (len(labels) - 1)
            peers[i] = len(labels) - 1
            fallback[i] = True
        else:
            result[:, members] = (values[:, members].sum(axis=1, keepdims=True) - values[:, members]) / (len(members) - 1)
            peers[members] = len(members) - 1
    return result, peers, fallback


def lag_matrix(channels, horizon, model="ols"):
    """Same oldest-first/interleaved layout and HAR windows as author oracle.

Return origins [20*bins-1, n-2], so the target is always the next grid bin.
The full grid is paired before any eligibility mask is applied.
"""
    from .author_protocol import har_windows
    values = np.asarray(channels, dtype=np.float64)
    if values.ndim != 2 or horizon not in (30, 60):
        raise ValueError("expected time x channel and 30/60m horizon")
    bins, history = 240 // horizon, 20 * (240 // horizon)
    if len(values) <= history:
        raise ValueError("insufficient predictor history")
    windows = np.lib.stride_tricks.sliding_window_view(values, history, axis=0)[:-1]
    windows = windows.transpose(0, 2, 1)
    if model != "har":
        return windows.reshape(len(windows), -1).copy()
    result = [windows[:, -1, 0]]
    for channel in range(values.shape[1]):
        result.extend(windows[:, -w:, channel].mean(axis=1) for w in har_windows(horizon))
        result.append(windows[:, ::bins, channel].mean(axis=1))
    return np.column_stack(result)
