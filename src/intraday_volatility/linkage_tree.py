"""Small, symmetric depth search on the existing XGBoost estimation protocol."""

import numpy as np
import sys
from .postdefense import PROJECT

sys.path.insert(0, str(PROJECT / "scripts"))
from train_fixed81_xgboost import new_model


def fit(panel, arm, members, splits, seed, cfg, dest, device):
    history = 20 * panel.bins
    # Sliding windows are views. Materialize only the selected rows as float32.
    x = np.lib.stride_tricks.sliding_window_view(
        panel.channels["own"].astype("float32"), history, axis=0
    )

    def data(idx):
        t, j = idx.T
        return x[t - history + 1, j], panel.targets(idx).astype("float32")

    tx, ty = data(splits["fit"])
    vx, vy = data(splits["val"])
    scores = []

    def build(depth, n, early):
        return new_model(
            dict(
                xgb_max_depth=depth,
                xgb_learning_rate=cfg["tree_lr"],
                seed=seed,
                patience=cfg["patience"],
            ),
            estimators=n,
            early_stopping=early,
            threads=2,
        )

    for depth in cfg["tree_depths"]:
        tree = build(depth, cfg["trees"], True)
        tree.fit(tx, ty, eval_set=[(vx, vy)], verbose=False)
        scores.append(
            dict(
                depth=depth,
                trees=tree.best_iteration + 1,
                validation_rmse=float(tree.best_score),
            )
        )
        del tree
    if not np.isfinite([r["validation_rmse"] for r in scores]).all():
        raise ValueError("nonfinite validation")
    best = min(scores, key=lambda r: (r["validation_rmse"], r["depth"]))
    model = build(best["depth"], best["trees"], False)
    model.fit(np.concatenate([tx, vx]), np.concatenate([ty, vy]), verbose=False)
    test, _ = data(splits["test"])
    pred = model.predict(test).astype(float)
    model.save_model(dest / "model.ubj")
    restored = build(best["depth"], best["trees"], False)
    restored.load_model(dest / "model.ubj")
    np.testing.assert_array_equal(restored.predict(test), pred)
    return pred, dict(candidates=scores, selected=best, device="cpu", reload_error=0.0)
