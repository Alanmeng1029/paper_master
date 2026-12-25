"""Restore a hash-checked subset from the local archives to a new cache."""

import prepare as prep

CACHE = prep.SOURCE / "thesis_supplement_20261218"
if __name__ == "__main__":
    prep.BASE = CACHE / "local"
    codes = set(prep.read(prep.OLD / "freeze.json")["members"]["81"])
    assert len(codes) == 81
    prep.restore(
        "observations_fixed81_daily", lambda p: p.endswith("/observations.parquet")
    )
    prep.restore(
        "observations_fixed81_zero_flags", lambda p: p.endswith("/observations.parquet")
    )
    prep.restore(
        "experiments_fixed81_nextday",
        lambda p: "window=" not in p
        and ("model=lstm/" in p or "model=ols/scheme=single/" in p)
        and p.endswith("predictions.parquet"),
    )
    prep.restore(
        "intervals_by_stock",
        lambda p: p.split("/")[2].split("=")[-1] in codes and p.endswith(".parquet"),
    )
    prep.restore(
        "industry_core_frozen_v1",
        lambda p: "/runs/task=" in p
        and "2daily/" in p
        and p.endswith("/seed=42/predictions.parquet")
        and ("scheme=B/" in p or "scheme=D/" in p),
    )
