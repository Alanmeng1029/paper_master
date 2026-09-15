"""Render standardized Intraday2Daily OLS coefficients for current-day slots."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml

from intraday_volatility.fixed81_nextday import nextday_fitting_windows
from intraday_volatility.io import atomic_json


ROOT = Path("artifacts/research_v3_author")
OUTPUT = ROOT / "reports_current/figure12_nextday_ols"
CONFIG = Path("configs/author_v3.yaml")
HORIZONS = (10, 30, 60)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slot_labels(horizon: int) -> list[str]:
    labels = []
    for start, minutes in ((9 * 60 + 30, 120), (13 * 60, 120)):
        for offset in range(0, minutes, horizon):
            left = start + offset
            right = left + horizon
            labels.append(
                f"{left // 60:02d}:{left % 60:02d}–{right // 60:02d}:{right % 60:02d}"
            )
    return labels


config = yaml.safe_load(CONFIG.read_text())
calendar = (
    pl.read_parquet(ROOT / "reference/trading_calendar.parquet")
    .filter(pl.col("is_observed_market_day"))
    .sort("trade_date")["trade_date"]
    .to_list()
)
windows = list(
    nextday_fitting_windows(
        len(calendar),
        initial=int(config["initial_train_days"]),
        step=int(config["update_days"]),
        warmup=20,
    )
)
if len(windows) != 5:
    raise ValueError("Figure 12 expects five expanding OOS windows")

records = []
inputs = {str(CONFIG): sha256(CONFIG)}
for horizon in HORIZONS:
    task = f"intraday{horizon}m2daily"
    data_root = ROOT / "nextday_fixed81" / f"task={task}"
    run = (
        ROOT
        / "experiments_fixed81_nextday"
        / f"task={task}"
        / "model=ols"
        / "scheme=augmented"
    )
    run_paths = [run / name for name in ("manifest.json", "validation.json", "models.json")]
    validation = json.loads(run_paths[1].read_text())
    if validation.get("status") != "passed" or validation.get("bounded"):
        raise SystemExit(f"unvalidated OLS Augmented run: {run}")
    inputs.update({str(path): sha256(path) for path in run_paths})
    models = json.loads(run_paths[2].read_text())["models"]
    lookup = {model["window"]: model for model in models}
    stock_paths = sorted(data_root.glob("stock=*/rows.parquet"))
    if len(stock_paths) != 81:
        raise ValueError(f"incomplete fixed81 next-day inputs for {task}")
    frames = [pl.read_parquet(path) for path in stock_paths]
    bins = 240 // horizon
    labels = slot_labels(horizon)
    if len(labels) != bins:
        raise AssertionError("slot label count differs from intraday bins")
    for window_index, window in enumerate(windows):
        model = lookup[window_index]
        columns = model["features"]
        beta = np.asarray(model["beta"], dtype=float)
        if len(beta) != len(columns) + 1:
            raise ValueError("stored OLS coefficient width differs from feature schema")
        train = pl.concat(
            [
                frame.filter(
                    (pl.col("trade_date") >= calendar[window["train_start"]])
                    & (pl.col("trade_date") < calendar[window["train_end"]])
                    & pl.col("sample_eligible")
                )
                for frame in frames
            ]
        )
        standard_deviation = train.select(columns).to_numpy().std(axis=0, ddof=0)
        if not np.isfinite(standard_deviation).all() or np.any(standard_deviation <= 0):
            raise ValueError("invalid training standard deviation for standardized coefficients")
        standardized = beta[1:] * standard_deviation
        for channel in ("own", "market"):
            prefix = f"{channel}_i2d_"
            indices = [index for index, column in enumerate(columns) if column.startswith(prefix)]
            # The first 19 inputs are prior daily RVs; the remainder are the
            # current day's ordered, non-overlapping intraday slots.
            current = indices[19:]
            if len(current) != bins:
                raise ValueError(f"wrong current-day slot count for {task} {channel}")
            for slot, feature_index in enumerate(current):
                records.append(
                    {
                        "horizon_minutes": horizon,
                        "window": window_index,
                        "channel": channel,
                        "slot": slot,
                        "time_range": labels[slot],
                        "raw_beta": float(beta[feature_index + 1]),
                        "training_x_std": float(standard_deviation[feature_index]),
                        "standardized_input_coefficient": float(standardized[feature_index]),
                    }
                )

coefficients = pl.DataFrame(records).sort(["horizon_minutes", "channel", "slot", "window"])
summary = (
    coefficients.group_by("horizon_minutes", "channel", "slot", "time_range")
    .agg(
        pl.col("standardized_input_coefficient").mean().alias("mean_coefficient"),
        pl.col("standardized_input_coefficient").std().alias("window_std"),
        pl.col("standardized_input_coefficient").min().alias("window_min"),
        pl.col("standardized_input_coefficient").max().alias("window_max"),
    )
    .sort(["horizon_minutes", "channel", "slot"])
)

closing_ranks = []
for horizon in HORIZONS:
    own = summary.filter(
        (pl.col("horizon_minutes") == horizon) & (pl.col("channel") == "own")
    ).sort("slot")
    magnitude = np.abs(own["mean_coefficient"].to_numpy())
    closing_ranks.append(
        {
            "horizon_minutes": horizon,
            "closing_time_range": own["time_range"][-1],
            "closing_mean_coefficient": float(own["mean_coefficient"][-1]),
            "closing_absolute_rank_descending": int(
                np.where(np.argsort(-magnitude) == len(magnitude) - 1)[0][0] + 1
            ),
            "slots": len(magnitude),
        }
    )

OUTPUT.mkdir(parents=True, exist_ok=True)
coefficients.write_csv(OUTPUT / "coefficients_by_window.csv")
summary.write_csv(OUTPUT / "coefficient_summary.csv")
pl.DataFrame(closing_ranks).write_csv(OUTPUT / "closing_slot_ranks.csv")

fig, axes = plt.subplots(3, 1, figsize=(12, 10.5), constrained_layout=True)
colors = {"own": "#2f5aa8", "market": "#c44e52"}
for ax, horizon in zip(axes, HORIZONS, strict=True):
    for channel in ("own", "market"):
        selected = summary.filter(
            (pl.col("horizon_minutes") == horizon) & (pl.col("channel") == channel)
        ).sort("slot")
        x = selected["slot"].to_numpy()
        y = selected["mean_coefficient"].to_numpy()
        sd = selected["window_std"].to_numpy()
        ax.plot(x, y, marker="o", markersize=3.3, linewidth=1.25, color=colors[channel], label=channel.capitalize())
        ax.fill_between(x, y - sd, y + sd, color=colors[channel], alpha=0.13)
    selected = summary.filter(
        (pl.col("horizon_minutes") == horizon) & (pl.col("channel") == "own")
    ).sort("slot")
    step = 2 if horizon == 10 else 1
    ticks = np.arange(0, selected.height, step)
    ax.set_xticks(ticks, [selected["time_range"][int(i)] for i in ticks], rotation=38, ha="right")
    ax.axhline(0, color="#777777", linewidth=0.7)
    ax.set_title(f"{horizon}-minute current-day inputs")
    ax.set_ylabel("Effect of +1 training σ")
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, ncol=2, loc="upper right")
axes[-1].set_xlabel("A-share trading time")
fig.suptitle("Intraday2Daily OLS Augmented: standardized current-day coefficients", fontsize=15)
fig.savefig(OUTPUT / "figure_12_standardized_coefficients.png", dpi=220)
fig.savefig(OUTPUT / "figure_12_standardized_coefficients.svg")
plt.close(fig)

atomic_json(
    {
        "asset": "fixed81_figure_12_intraday2daily_ols_augmented",
        "horizons": list(HORIZONS),
        "windows": len(windows),
        "stocks": 81,
        "coefficient_definition": "raw OLS beta times population standard deviation of that input in the pooled training split; target remains in log-RV units",
        "uncertainty": "mean plus or minus one standard deviation across five expanding-window fits",
        "closing_slot_ranks": closing_ranks,
        "inputs": inputs,
        "script_hash": sha256(Path(__file__)),
    },
    OUTPUT / "manifest.json",
)
print(json.dumps({"output": str(OUTPUT), "closing_slot_ranks": closing_ranks}))
