"""Build a paper-aligned, publication-readable results atlas.

This renderer does not train or refit any model.  It reads the frozen CSV,
JSON, parquet and checkpoint-derived reports already present under
``artifacts/research_v3_author`` and writes a separate, reproducible atlas.

Run with the project ``ml311`` environment (pandas/pyarrow/matplotlib).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


FREQUENCIES = ("10m", "30m", "60m", "1d")
FREQUENCY_LABELS = {"10m": "10-min", "30m": "30-min", "60m": "60-min", "1d": "1-day"}
SCHEME_LABELS = {"single": "Single", "universal": "Universal", "augmented": "Augmented"}
MODEL_LABELS = {
    "sarima": "SARIMA",
    "har": "HAR",
    "harq": "HARQ",
    "shar": "SHAR",
    "ols": "OLS",
    "lasso": "LASSO",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "lstm": "LSTM",
}
PALETTE = {
    "blue": "#2C6DB2",
    "orange": "#E68632",
    "green": "#35964B",
    "red": "#C94C4C",
    "purple": "#7B61A8",
    "gray": "#666666",
    "light_blue": "#9CC4E4",
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, output: Path, stem: str) -> None:
    fig.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def md_table(frame: pd.DataFrame, float_digits: int = 6) -> str:
    view = frame.copy()
    for column in view.columns:
        if pd.api.types.is_float_dtype(view[column]):
            view[column] = view[column].map(lambda x: "" if pd.isna(x) else f"{x:.{float_digits}f}")
        else:
            view[column] = view[column].map(lambda x: "" if pd.isna(x) else str(x))
    header = "| " + " | ".join(map(str, view.columns)) + " |"
    rule = "|" + "|".join(["---"] * len(view.columns)) + "|"
    rows = ["| " + " | ".join(row.astype(str).tolist()) + " |" for _, row in view.iterrows()]
    return "\n".join([header, rule, *rows])


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def proposal_references() -> list[str]:
    """Reuse the thesis proposal bibliography, preserving its numbering."""
    proposal = Path(__file__).resolve().parents[1] / "docs/thesis/开题报告.md"
    body = proposal.read_text(encoding="utf-8")
    section = body.split("## 参考文献\n", 1)[1].split("\n## 附录", 1)[0]
    entries = [line for line in section.splitlines() if line.startswith("[") and line[1:2].isdigit()]
    if len(entries) != 22:
        raise ValueError(f"Expected 22 proposal references; found {len(entries)}")
    # Correct the Patton (2011) pagination against journal/author metadata.
    entries = [line.replace("2011, 160(1): 1-13.", "2011, 160(1): 246-256.")
               if "PATTON A J. Volatility forecast comparison" in line else line for line in entries]
    return entries


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def panel_label(axis, label: str) -> None:
    axis.text(0.01, 0.98, label, transform=axis.transAxes, va="top", ha="left", fontweight="bold")


def time_labels(horizon: int) -> list[str]:
    if horizon == 10:
        starts = list(range(9 * 60 + 30, 11 * 60 + 30, 10)) + list(range(13 * 60, 15 * 60, 10))
    elif horizon == 30:
        starts = list(range(9 * 60 + 30, 11 * 60 + 30, 30)) + list(range(13 * 60, 15 * 60, 30))
    elif horizon == 60:
        starts = [9 * 60 + 30, 10 * 60 + 30, 13 * 60, 14 * 60]
    else:
        raise ValueError(horizon)
    labels = []
    for start in starts:
        end = start + horizon
        labels.append(f"{start // 60:02d}:{start % 60:02d}–{end // 60:02d}:{end % 60:02d}")
    return labels


def load_observation_panel(root: Path, horizon: int) -> pd.DataFrame:
    files = sorted((root / "observations_fixed81_zero_flags" / f"horizon={horizon}").glob("stock=*/observations.parquet"))
    if len(files) != 81:
        raise RuntimeError(f"expected 81 observation files for {horizon}m, found {len(files)}")
    return pd.concat(
        [pd.read_parquet(path, columns=["trade_date", "slot", "ts_code", "log_rv", "return"]) for path in files],
        ignore_index=True,
    )


def pairwise_upper(pivot: pd.DataFrame) -> np.ndarray:
    corr = pivot.corr(min_periods=max(20, int(len(pivot) * 0.5))).to_numpy()
    return corr[np.triu_indices_from(corr, k=1)]


def build_figure_1(root: Path, current: Path, output: Path) -> pd.DataFrame:
    panels: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    rows: list[dict] = []
    cached_10m: pd.DataFrame | None = None
    for horizon in (10, 30, 60):
        data = load_observation_panel(root, horizon)
        if horizon == 10:
            cached_10m = data
        index = ["trade_date", "slot"]
        rv = pairwise_upper(data.pivot(index=index, columns="ts_code", values="log_rv"))
        ret = pairwise_upper(data.pivot(index=index, columns="ts_code", values="return"))
        key = f"{horizon}m"
        panels[key] = (ret, rv)
        for metric, values in (("return", ret), ("RV", rv)):
            rows.extend({"frequency": key, "metric": metric, "pairwise_correlation": float(v)} for v in values)
    assert cached_10m is not None
    daily = cached_10m.assign(rv=np.exp(cached_10m["log_rv"]))
    daily = daily.groupby(["trade_date", "ts_code"], as_index=False).agg(rv=("rv", "sum"), **{"return": ("return", "sum")})
    daily["log_rv"] = np.log(daily["rv"].clip(lower=np.finfo(float).tiny))
    daily_rv = pairwise_upper(daily.pivot(index="trade_date", columns="ts_code", values="log_rv"))
    daily_ret = pairwise_upper(daily.pivot(index="trade_date", columns="ts_code", values="return"))
    panels["1d"] = (daily_ret, daily_rv)
    for metric, values in (("return", daily_ret), ("RV", daily_rv)):
        rows.extend({"frequency": "1d", "metric": metric, "pairwise_correlation": float(v)} for v in values)

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.1), sharex=True, sharey=True)
    for idx, (axis, frequency) in enumerate(zip(axes.flat, FREQUENCIES, strict=True)):
        ret, rv = panels[frequency]
        bins = np.linspace(-0.25, 0.9, 42)
        axis.hist(ret, bins=bins, density=True, alpha=0.72, color=PALETTE["blue"], label="Return")
        axis.hist(rv, bins=bins, density=True, alpha=0.65, color=PALETTE["orange"], label="Realized volatility")
        axis.axvline(np.nanmean(ret), color=PALETTE["blue"], linestyle="--", linewidth=1.2)
        axis.axvline(np.nanmean(rv), color=PALETTE["orange"], linestyle="--", linewidth=1.2)
        axis.set_title(FREQUENCY_LABELS[frequency])
        axis.set_xlim(-0.25, 0.9)
        panel_label(axis, f"({chr(97 + idx)})")
        if idx >= 2:
            axis.set_xlabel("Pairwise Pearson correlation")
        if idx % 2 == 0:
            axis.set_ylabel("Density")
    axes[0, 0].legend(frameon=True)
    fig.suptitle("Figure 1. Pairwise correlations of returns and realized volatility", y=1.01)
    fig.tight_layout()
    save_figure(fig, output, "figure_01_pairwise_correlations")
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "figure_01_pairwise_correlations.csv", index=False)
    return frame


def build_figure_2(current: Path, output: Path) -> pd.DataFrame:
    frame = pd.read_csv(current / "figure2_daily_rv/daily_log_rv_cross_section.csv", parse_dates=["trade_date"])
    fig, axis = plt.subplots(figsize=(10.4, 4.6))
    axis.fill_between(frame.trade_date, frame.p05, frame.p95, color=PALETTE["red"], alpha=0.17, label="5th–95th percentile")
    axis.fill_between(frame.trade_date, frame.p25, frame.p75, color=PALETTE["green"], alpha=0.28, label="25th–75th percentile")
    axis.plot(frame.trade_date, frame.cross_sectional_mean, color=PALETTE["blue"], linewidth=1.0, label="Cross-sectional mean")
    axis.set(title="Figure 2. Daily realized volatility across the fixed 81-stock universe", xlabel="Trading date", ylabel="Daily realized volatility (log)")
    axis.xaxis.set_major_locator(mdates.YearLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axis.legend(ncol=3, loc="upper center", frameon=True)
    bad = frame.loc[frame.zero_rv_stocks.idxmax()]
    regular = frame.loc[frame.zero_rv_stocks == 0]
    lower = float(regular.p05.quantile(0.002) - 0.35)
    upper = float(frame.p95.quantile(0.998) + 0.25)
    axis.set_ylim(lower, upper)
    axis.annotate(
        f"Off scale: {bad.trade_date:%Y-%m-%d}, p05={bad.p05:.2f}\n{int(bad.zero_rv_stocks)} zero-RV stocks",
        xy=(bad.trade_date, lower + 0.02),
        xytext=(35, 18), textcoords="offset points", color="#A52A2A",
        arrowprops={"arrowstyle": "->", "color": "#A52A2A", "lw": 0.8},
    )
    axis.scatter([bad.trade_date], [lower + 0.03], marker="v", s=42, color="#A52A2A", zorder=5, clip_on=False)
    fig.tight_layout()
    save_figure(fig, output, "figure_02_daily_log_rv")
    frame.to_csv(output / "figure_02_daily_log_rv.csv", index=False)
    return frame


def build_figure_3(current: Path, output: Path) -> pd.DataFrame:
    frame = pd.read_csv(current / "commonality/diurnal_log_rv.csv")
    frame = frame.loc[frame.horizon_minutes == 30].sort_values("slot").reset_index(drop=True)
    labels = time_labels(30)
    x = np.arange(len(frame))
    fig, axis = plt.subplots(figsize=(8.7, 4.3))
    axis.fill_between(x, frame.p05, frame.p95, color=PALETTE["red"], alpha=0.16, label="5th–95th percentile")
    axis.fill_between(x, frame.p25, frame.p75, color=PALETTE["green"], alpha=0.26, label="25th–75th percentile")
    axis.plot(x, frame.mean_log_rv, color=PALETTE["blue"], marker="o", linewidth=1.5, label="Cross-sectional mean")
    axis.set(title="Figure 3. Diurnal realized volatility (30-minute intervals)", xlabel="A-share trading time", ylabel="30-minute realized volatility (log)")
    axis.set_xticks(x, labels, rotation=35, ha="right")
    axis.axvspan(3.5, 3.65, color="#EEEEEE", alpha=0.9)
    axis.legend(ncol=3, loc="best", frameon=True)
    fig.tight_layout()
    save_figure(fig, output, "figure_03_diurnal_log_rv")
    frame.assign(time_range=labels).to_csv(output / "figure_03_diurnal_log_rv.csv", index=False)
    return frame


def build_figure_4(current: Path, output: Path) -> pd.DataFrame:
    frame = pd.read_csv(current / "commonality_daily_intraday/monthly_commonality_panel.csv")
    frame["date"] = pd.to_datetime(frame.period.astype(str) + "-01")
    fig, axis = plt.subplots(figsize=(10.1, 4.6))
    colours = {"10m": PALETTE["blue"], "30m": PALETTE["orange"], "60m": PALETTE["green"], "daily": PALETTE["red"]}
    labels = {"10m": "10-min", "30m": "30-min", "60m": "60-min", "daily": "1-day"}
    for frequency in ("10m", "30m", "60m", "daily"):
        part = frame.loc[frame.frequency == frequency].sort_values("date")
        axis.plot(part.date, part.stock_equal_adjusted_r_squared, linewidth=1.1, color=colours[frequency], label=labels[frequency])
    axis.set(title="Figure 4. Monthly commonality in realized volatility", xlabel="Calendar month", ylabel="Stock-equal adjusted $R^2$")
    axis.set_ylim(-0.05, 0.82)
    axis.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    axis.xaxis.set_major_locator(mdates.YearLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axis.legend(ncol=4, loc="upper center", frameon=True)
    fig.tight_layout()
    save_figure(fig, output, "figure_04_monthly_commonality")
    frame.to_csv(output / "figure_04_monthly_commonality.csv", index=False)
    return frame


def build_figure_5(current: Path, output: Path) -> pd.DataFrame:
    frame = pd.read_csv(current / "slot_commonality_corrected/slot_summary.csv")
    frame = frame.loc[(frame.horizon_minutes == 30) & (frame["sample"] == "complete_observation")].sort_values("slot")
    labels = time_labels(30)
    x = np.arange(len(frame))
    fig, axis = plt.subplots(figsize=(8.7, 4.3))
    axis.errorbar(x, frame.mean_adjusted_r_squared, yerr=frame.std_across_stocks, marker="o", linewidth=1.4, capsize=3, color=PALETTE["blue"], ecolor=PALETTE["gray"], label="Mean ± cross-stock SD")
    axis.set(title="Figure 5. Intraday commonality by half-hour", xlabel="A-share trading time", ylabel="Adjusted $R^2$")
    axis.set_xticks(x, labels, rotation=35, ha="right")
    axis.set_ylim(0.07, 0.34)
    axis.yaxis.set_major_formatter(lambda v, pos: f"{v:.0%}")
    axis.legend(frameon=True)
    fig.tight_layout()
    save_figure(fig, output, "figure_05_slot_commonality")
    frame.assign(time_range=labels).to_csv(output / "figure_05_slot_commonality.csv", index=False)
    return frame


def rounded_box(axis, xy, width, height, text, facecolor, fontsize=9) -> FancyBboxPatch:
    patch = FancyBboxPatch(xy, width, height, boxstyle="round,pad=0.02,rounding_size=0.02", fc=facecolor, ec="#555555", lw=0.9)
    axis.add_patch(patch)
    axis.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", fontsize=fontsize)
    return patch


def arrow(axis, start, end) -> None:
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, lw=1.0, color="#444444"))


def build_figure_6(output: Path) -> None:
    fig, axis = plt.subplots(figsize=(9.0, 3.5))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    rounded_box(axis, (0.02, 0.38), 0.16, 0.24, "Lagged own RV\n+ market RV", "#EAF2F8")
    for idx, y in enumerate((0.72, 0.45, 0.18), 1):
        rounded_box(axis, (0.27, y - 0.09), 0.17, 0.18, f"Tree {idx}\nrecursive splits", "#FDF2E9")
        arrow(axis, (0.18, 0.50), (0.27, y))
        rounded_box(axis, (0.51, y - 0.07), 0.13, 0.14, f"$f_{idx}(x)$", "#F4ECF7")
        arrow(axis, (0.44, y), (0.51, y))
        arrow(axis, (0.64, y), (0.76, 0.50))
    rounded_box(axis, (0.76, 0.38), 0.21, 0.24, "$\\hat{RV}=\\sum_b f_b(x)$\nboosted prediction", "#E8F8F5")
    axis.text(0.5, 0.96, "Figure 6. Tree-ensemble forecasting mechanism", ha="center", va="top", fontsize=11)
    axis.text(0.5, 0.04, "Conceptual diagram; no empirical quantity is encoded by box size.", ha="center", color="#666666", fontsize=8.5)
    fig.tight_layout()
    save_figure(fig, output, "figure_06_tree_ensemble_schematic")


def delta_panels(current: Path) -> dict[str, pd.DataFrame]:
    intraday = pd.read_csv(current / "commonality/ols_commonality_improvement.csv")
    daily = pd.read_csv(current / "figures7_8_daily/figure_7_daily_monthly_qlike.csv")
    panels: dict[str, pd.DataFrame] = {}
    for horizon, frequency in ((10, "10m"), (30, "30m"), (60, "60m")):
        part = intraday.loc[(intraday.horizon_minutes == horizon) & (intraday.kind == "monthly_delta")].copy()
        part = part.rename(columns={"group": "comparison", "value": "reduction"})
        panels[frequency] = part
    daily = daily.rename(columns={"qlike_reduction": "reduction"})
    panels["1d"] = daily
    return panels


def build_figure_7(current: Path, output: Path) -> pd.DataFrame:
    panels = delta_panels(current)
    labels = {
        "single_minus_universal": "Univ − Single",
        "universal_minus_augmented": "Aug − Univ",
        "single_minus_augmented": "Aug − Single",
    }
    colours = dict(zip(labels, (PALETTE["blue"], PALETTE["orange"], PALETTE["green"]), strict=True))
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.2), sharex=True)
    exported = []
    for idx, (axis, frequency) in enumerate(zip(axes.flat, FREQUENCIES, strict=True)):
        part = panels[frequency].copy()
        part["date"] = pd.to_datetime(part.period.astype(str) + "-01")
        all_delta = -part.reduction.to_numpy(dtype=float)
        display_limit = max(0.06, float(np.quantile(np.abs(all_delta), 0.90) * 1.35))
        panel_extremes = []
        for comparison in labels:
            line = part.loc[part.comparison == comparison].sort_values("date")
            delta = -line.reduction
            shown = delta.clip(-display_limit, display_limit)
            axis.plot(line.date, shown, linewidth=0.9, marker="o", markersize=2.3, color=colours[comparison], label=labels[comparison])
            mean_shown = float(np.clip(delta.mean(), -display_limit, display_limit))
            axis.axhline(mean_shown, color=colours[comparison], linestyle="--", linewidth=0.75, alpha=0.75)
            for period, date_value, raw_value, shown_value in zip(line.period, line.date, delta, shown, strict=True):
                offscale = abs(raw_value) > display_limit
                exported.append({"frequency": frequency, "period": period, "comparison": labels[comparison], "delta_qlike": float(raw_value), "display_value": float(shown_value), "offscale": bool(offscale)})
                if offscale:
                    marker = "^" if raw_value > 0 else "v"
                    axis.scatter([date_value], [shown_value], marker=marker, s=35, color=colours[comparison], edgecolor="white", linewidth=0.4, zorder=6, clip_on=False)
                    panel_extremes.append((abs(raw_value), date_value, float(raw_value)))
        axis.axhline(0, color="#333333", linewidth=0.7)
        axis.set_ylim(-display_limit * 1.12, display_limit * 1.12)
        if panel_extremes:
            _, date_value, raw_value = max(panel_extremes)
            axis.text(
                0.98,
                0.95,
                f"Largest off-scale\n{date_value:%Y-%m}: {raw_value:+.2f}",
                transform=axis.transAxes,
                ha="right",
                va="top",
                fontsize=7.1,
                color="#555555",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.5},
            )
        axis.set_title(f"OLS, {FREQUENCY_LABELS[frequency]}")
        axis.set_ylabel("$\\Delta$QLIKE")
        axis.xaxis.set_major_locator(mdates.YearLocator())
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        panel_label(axis, f"({chr(97 + idx)})")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.005), frameon=True)
    axes[1, 0].set_xlabel("Calendar month")
    axes[1, 1].set_xlabel("Calendar month")
    fig.suptitle("Figure 7. Pairwise monthly QLIKE differences across training schemes\nNegative values indicate improvement; triangles mark off-scale raw extremes retained in CSV", y=1.02)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    save_figure(fig, output, "figure_07_ols_monthly_delta_qlike")
    frame = pd.DataFrame(exported)
    frame.to_csv(output / "figure_07_ols_monthly_delta_qlike.csv", index=False)
    return frame


def build_figure_8(current: Path, output: Path) -> pd.DataFrame:
    intraday = pd.read_csv(current / "figure8_corrected/quintile_summary.csv")
    daily = pd.read_csv(current / "figures7_8_daily/figure_8_daily_quintiles.csv")
    intraday_detail = pd.read_csv(current / "figure8_corrected/stock_commonality_and_oos_qlike.csv")
    daily_detail = pd.read_csv(current / "figures7_8_daily/figure_8_daily_stock_detail.csv")
    labels = {
        "single_minus_universal": "Univ − Single",
        "universal_minus_augmented": "Aug − Univ",
        "single_minus_augmented": "Aug − Single",
    }
    colours = (PALETTE["blue"], PALETTE["orange"], PALETTE["green"])
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.2))
    exported = []
    width = 0.24
    for idx, (axis, frequency) in enumerate(zip(axes.flat, FREQUENCIES, strict=True)):
        if frequency == "1d":
            part = daily.copy()
            detail = daily_detail.copy()
        else:
            part = intraday.loc[intraday.horizon_minutes == int(frequency[:-1])].copy()
            detail = intraday_detail.loc[intraday_detail.horizon_minutes == int(frequency[:-1])].copy()
        x = np.arange(1, 6)
        raw_means = np.concatenate([-part.sort_values("quintile")[column].to_numpy() for column in labels])
        sorted_abs = np.sort(np.abs(raw_means))
        reference = sorted_abs[-2] if len(sorted_abs) > 1 else sorted_abs[-1]
        display_limit = max(0.03, float(reference * 1.35))
        for offset, ((column, label), colour) in enumerate(zip(labels.items(), colours, strict=True)):
            values = -part.sort_values("quintile")[column].to_numpy()
            positions = x + (offset - 1) * width
            shown = np.clip(values, -display_limit, display_limit)
            axis.bar(positions, shown, width=width, label=label, color=colour)
            medians = -detail.groupby("quintile")[column].median().reindex(x).to_numpy()
            axis.scatter(positions, medians, marker="D", s=17, color="#222222", edgecolor="white", linewidth=0.35, zorder=6, label="Stock median" if idx == 0 and offset == 0 else None)
            for q, position, raw_value, shown_value, median_value in zip(x, positions, values, shown, medians, strict=True):
                offscale = abs(raw_value) > display_limit
                exported.append({"frequency": frequency, "quintile": int(q), "comparison": label, "mean_delta_qlike": float(raw_value), "median_delta_qlike": float(median_value), "display_value": float(shown_value), "offscale": bool(offscale)})
                if offscale:
                    marker = "^" if raw_value > 0 else "v"
                    axis.scatter([position], [shown_value], marker=marker, s=35, color=colour, edgecolor="white", linewidth=0.4, zorder=7, clip_on=False)
                    axis.annotate(f"{raw_value:+.3f}", xy=(position, shown_value), xytext=(0, 8 if raw_value > 0 else -10), textcoords="offset points", ha="center", va="bottom" if raw_value > 0 else "top", fontsize=6.9, rotation=45)
        axis.axhline(0, color="#333333", linewidth=0.7)
        axis.set_ylim(-display_limit * 1.2, display_limit * 1.2)
        axis.set_xticks(x, [f"Q{q}" for q in x])
        axis.set_title(f"OLS, {FREQUENCY_LABELS[frequency]}")
        axis.set_xlabel("Commonality quintile")
        axis.set_ylabel("$\\Delta$QLIKE")
        panel_label(axis, f"({chr(97 + idx)})")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.005), frameon=True)
    fig.suptitle("Figure 8. Pairwise QLIKE differences sorted by stock commonality\nBars = paper-style stock means; diamonds = stock medians; triangles = off-scale raw means", y=1.02)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    save_figure(fig, output, "figure_08_ols_commonality_quintiles")
    frame = pd.DataFrame(exported)
    frame.to_csv(output / "figure_08_ols_commonality_quintiles.csv", index=False)
    return frame


def build_figure_9(current: Path, output: Path) -> pd.DataFrame:
    frame = pd.read_csv(current / "figures9_10/figure_9_importance_summary.csv")
    models = ("ols", "mlp", "lstm")
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), sharey=True)
    for idx, (axis, model) in enumerate(zip(axes, models, strict=True)):
        part = frame.loc[frame.model == model].copy()
        for channel, colour, label in (("own", PALETTE["blue"], "Individual RV"), ("market", PALETTE["orange"], "Market RV")):
            line = part.loc[part.channel == channel].sort_values("position")
            axis.plot(line.position + 1, line.normalized_importance, marker="o", markersize=2.8, linewidth=1.0, color=colour, label=label)
        axis.axvline(19.5, color="#777777", linestyle=":", linewidth=0.9)
        axis.set_title(MODEL_LABELS[model])
        axis.set_xlabel("Lag/feature position")
        axis.set_xticks([1, 5, 10, 15, 19, 20, 21, 22, 23])
        axis.set_xticklabels(["19", "15", "10", "5", "1", "Open", "AM2", "PM1", "Close"], rotation=45, ha="right")
        panel_label(axis, f"({chr(97 + idx)})")
    axes[0].set_ylabel("Normalized sensitivity")
    axes[0].legend(frameon=True)
    fig.suptitle("Figure 9. Relative importance of individual and market RV inputs (60m→Daily)", y=1.01)
    fig.tight_layout()
    save_figure(fig, output, "figure_09_model_sensitivity")
    frame.to_csv(output / "figure_09_model_sensitivity.csv", index=False)
    return frame


def build_figure_10(current: Path, output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(current / "figures9_10/figure_10_partial_dependence_by_window.csv")
    frame = raw.groupby(["model", "own_close_rv_quantile", "market_close_rv_quantile"], as_index=False).prediction_log_rv.mean()
    summary = pd.read_csv(current / "figures9_10/figure_10_interaction_summary.csv")
    models = ("ols", "mlp", "lstm")
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), sharey=True)
    for idx, (axis, model) in enumerate(zip(axes, models, strict=True)):
        part = frame.loc[frame.model == model]
        market_quantiles = sorted(part.market_close_rv_quantile.unique())
        colours = plt.cm.viridis(np.linspace(0.12, 0.9, len(market_quantiles)))
        for colour, market_q in zip(colours, market_quantiles, strict=True):
            line = part.loc[part.market_close_rv_quantile == market_q].sort_values("own_close_rv_quantile")
            axis.plot(line.own_close_rv_quantile, line.prediction_log_rv, color=colour, linewidth=1.25, label=f"Market Q{int(market_q * 100)}")
        did = summary.loc[summary.model == model, "absolute_did_over_training_target_sd"].iloc[0]
        axis.set_title(f"{MODEL_LABELS[model]}  | interaction={did:.2%} σ")
        axis.set_xlabel("Individual close-RV quantile")
        panel_label(axis, f"({chr(97 + idx)})")
    axes[0].set_ylabel("Predicted next-day log RV")
    axes[-1].legend(frameon=True, loc="best")
    fig.suptitle("Figure 10. Partial dependence between individual and market close RV\nOther predictors fixed; curves averaged across five rolling windows", y=1.03)
    fig.tight_layout()
    save_figure(fig, output, "figure_10_own_market_interaction")
    frame.to_csv(output / "figure_10_partial_dependence.csv", index=False)
    summary.to_csv(output / "figure_10_interaction_summary.csv", index=False)
    return frame, summary


def build_figure_11(output: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 3.8), sharex=True)
    for idx, (axis, title) in enumerate(zip(axes, ("Traditional Daily2Daily", "Intraday2Daily"), strict=True)):
        axis.set_xlim(0, 10)
        axis.set_ylim(0, 1)
        axis.axis("off")
        for day in range(4):
            x0 = 0.45 + day * 2.0
            axis.add_patch(Rectangle((x0, 0.32), 1.4, 0.28, facecolor="#D9EAF7", edgecolor=PALETTE["blue"], lw=0.8))
            if idx == 0:
                axis.text(x0 + 0.7, 0.46, f"Daily RV $t-{3-day}$", ha="center", va="center", fontsize=8)
            else:
                for cut in np.linspace(x0, x0 + 1.4, 5):
                    axis.plot([cut, cut], [0.32, 0.60], color="white", linewidth=1.0)
                axis.text(x0 + 0.7, 0.46, f"Intraday RV blocks\n$t-{3-day}$", ha="center", va="center", fontsize=7.5)
        axis.add_patch(Rectangle((8.45, 0.27), 1.05, 0.38, facecolor="#F7CCCC", edgecolor=PALETTE["red"], lw=1.1))
        axis.text(8.98, 0.46, "Next-day\nRV", ha="center", va="center", fontsize=8.5)
        arrow(axis, (7.88, 0.46), (8.43, 0.46))
        axis.text(0.02, 0.82, f"({chr(97 + idx)}) {title}", transform=axis.transAxes, fontweight="bold")
    fig.suptitle("Figure 11. Daily volatility forecasting: aggregated daily versus intraday predictors", y=0.99)
    fig.tight_layout()
    save_figure(fig, output, "figure_11_intraday2daily_schematic")


def build_figure_12(current: Path, output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    coefficients = pd.read_csv(current / "figure12_nextday_ols/coefficient_summary.csv")
    coefficients = coefficients.loc[coefficients.horizon_minutes == 30].copy()
    ablation = pd.read_csv(current / "figure12_lstm_ablation/summary.csv")
    labels = time_labels(30)
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.8), gridspec_kw={"height_ratios": [1.35, 1.0]})
    axis = axes[0]
    for channel, colour, label in (("own", PALETTE["blue"], "Individual RV"), ("market", PALETTE["red"], "Market RV")):
        part = coefficients.loc[coefficients.channel == channel].sort_values("slot")
        x = np.arange(len(part))
        axis.errorbar(x, part.mean_coefficient, yerr=part.window_std, marker="o", capsize=2.5, linewidth=1.2, color=colour, label=label)
    axis.axhline(0, color="#333333", linewidth=0.7)
    axis.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
    axis.set_ylabel("Standardized coefficient")
    axis.set_title("(a) Intraday2Daily OLS Augmented: 30-minute coefficients")
    axis.legend(frameon=True)

    axis = axes[1]
    order = ["drop_early_afternoon60m", "drop_close60m", "drop_open60m"]
    pretty = {"drop_early_afternoon60m": "Drop early-afternoon 60m", "drop_close60m": "Drop close 60m", "drop_open60m": "Drop open 60m"}
    part = ablation.set_index("variant").loc[order].reset_index()
    bars = axis.bar(np.arange(len(part)), part.delta_qlike_vs_full, color=[PALETTE["gray"], PALETTE["orange"], PALETTE["blue"]])
    axis.bar_label(bars, labels=[f"{v:+.6f}" for v in part.delta_qlike_vs_full], padding=3, fontsize=8.5)
    axis.set_xticks(np.arange(len(part)), [pretty[v] for v in part.variant], rotation=10)
    axis.set_ylabel("$\\Delta$QLIKE vs full model")
    axis.set_title("(b) 60m→Daily LSTM Augmented retraining ablation")
    axis.axhline(0, color="#333333", linewidth=0.7)
    fig.suptitle("Figure 12. Time-of-day predictive value", y=1.01)
    fig.tight_layout()
    save_figure(fig, output, "figure_12_time_of_day_value")
    coefficients.to_csv(output / "figure_12_ols_30m_coefficients.csv", index=False)
    ablation.to_csv(output / "figure_12_lstm_ablation.csv", index=False)
    return coefficients, ablation


def build_table_1(root: Path, tables: Path) -> pd.DataFrame:
    members = pd.read_parquet(root / "reference/fixed_universe/members.parquet", columns=["ts_code"])
    instruments = pd.read_parquet(root / "reference/instruments.parquet", columns=["ts_code", "industry"])
    merged = members.merge(instruments, on="ts_code", how="left").fillna({"industry": "Unclassified"})
    rows = []
    for industry, part in merged.groupby("industry", sort=False):
        tickers = " ".join(sorted(code.split(".")[0] for code in part.ts_code))
        rows.append({"Sector": industry, "Number": len(part), "Tickers": tickers})
    frame = pd.DataFrame(rows).sort_values(["Number", "Sector"], ascending=[False, True]).reset_index(drop=True)
    frame.to_csv(tables / "table_01_sample_composition.csv", index=False)
    return frame


def build_table_2(root: Path, current: Path, tables: Path) -> pd.DataFrame:
    summary = pd.read_csv(current / "commonality_daily_intraday/comparison_summary.csv")
    panel = pd.read_csv(current / "commonality_daily_intraday/monthly_commonality_panel.csv")
    panel["period"] = panel.period.astype(str)
    correlations = {}
    for frequency, horizon in (("10m", 10), ("30m", 30), ("60m", 60)):
        market = pd.read_parquet(root / "observations_fixed81_zero_flags" / f"horizon={horizon}" / "market_observations.parquet", columns=["trade_date", "market_log_rv"])
        market["period"] = pd.to_datetime(market.trade_date).dt.to_period("M").astype(str)
        monthly = market.groupby("period", as_index=False).market_log_rv.mean()
        joined = panel.loc[panel.frequency == frequency, ["period", "stock_equal_adjusted_r_squared"]].merge(monthly, on="period", how="inner")
        correlations[frequency] = joined.stock_equal_adjusted_r_squared.corr(joined.market_log_rv)
    daily_market = pd.read_csv(current / "figure2_daily_rv/daily_log_rv_cross_section.csv")
    daily_market["period"] = pd.to_datetime(daily_market.trade_date).dt.to_period("M").astype(str)
    daily_monthly = daily_market.groupby("period", as_index=False).cross_sectional_mean.mean()
    joined = panel.loc[panel.frequency == "daily", ["period", "stock_equal_adjusted_r_squared"]].merge(daily_monthly, on="period", how="inner")
    correlations["daily"] = joined.stock_equal_adjusted_r_squared.corr(joined.cross_sectional_mean)
    frame = summary[["frequency", "mean_monthly_stock_equal_adjusted_r_squared", "std_over_months", "common_months"]].copy()
    frame["Corr. with market log RV"] = frame.frequency.map(correlations)
    frame["Frequency"] = frame.frequency.map({"10m": "10-min", "30m": "30-min", "60m": "60-min", "daily": "1-day"})
    frame = frame[["Frequency", "mean_monthly_stock_equal_adjusted_r_squared", "std_over_months", "Corr. with market log RV", "common_months"]]
    frame.columns = ["Frequency", "Mean", "Std", "Corr. with market log RV", "Months"]
    frame.to_csv(tables / "table_02_commonality_statistics.csv", index=False)
    return frame


def candidate_parts(candidate: str) -> tuple[str, str]:
    model, scheme = candidate.rsplit("_", 1)
    return model, scheme


def build_daily_table3(current: Path) -> pd.DataFrame:
    pieces = []
    nonlinear = pd.read_csv(current / "nextday_nonlinear/summary.csv")
    pieces.append(nonlinear.loc[nonlinear.task == "daily2daily", ["model", "scheme", "rows", "stock_equal_qlike", "stock_equal_log_mse"]])
    xgb = pd.read_csv(current / "nextday_xgboost/summary.csv")
    xgb = xgb.loc[(xgb.task == "daily2daily") & (xgb.scheme == "single")].assign(model="xgboost")
    pieces.append(xgb[["model", "scheme", "rows", "stock_equal_qlike", "stock_equal_log_mse"]])
    linear = pd.read_csv(current / "nextday_linear_all/summary.csv")
    pieces.append(linear.loc[linear.task == "daily2daily", ["model", "scheme", "rows", "stock_equal_qlike", "stock_equal_log_mse"]])
    robust = pd.read_csv(current / "nextday_robustness/summary.csv")
    robust = robust.loc[(robust.task == "daily2daily") & (robust.model == "sarima")]
    pieces.append(robust[["model", "scheme", "rows", "stock_equal_qlike", "stock_equal_log_mse"]])
    documented_lasso = pd.DataFrame(
        [
            {"model": "lasso", "scheme": "single", "rows": 87388, "stock_equal_qlike": 6.211877, "stock_equal_log_mse": 0.203494},
            {"model": "lasso", "scheme": "universal", "rows": 87388, "stock_equal_qlike": 0.289716, "stock_equal_log_mse": 0.198432},
        ]
    )
    pieces.append(documented_lasso)
    frame = pd.concat(pieces, ignore_index=True).drop_duplicates(["model", "scheme"], keep="first")
    return frame


def build_table_3(current: Path, tables: Path) -> pd.DataFrame:
    rows = []
    for frequency, horizon in (("10m", 10), ("30m", 30), ("60m", 60)):
        for item in read_json(current / f"horizon={horizon}" / "summary.json"):
            model, scheme = candidate_parts(item["candidate"])
            rows.append({"frequency": frequency, "model": model, "scheme": scheme, "rows": item["n"], "qlike": item["qlike"], "log_mse": item["log_mse"], "ru_percent": item["ru_percent"]})
    daily = build_daily_table3(current)
    utility = pd.read_parquet(current / "table3_utility/summary.parquet")
    daily_ru = utility.loc[utility.frequency == "1d", ["candidate", "stock_equal_ru_percent"]].copy()
    daily_ru[["model", "scheme"]] = daily_ru.candidate.str.rsplit("_", n=1, expand=True)
    daily = daily.merge(daily_ru[["model", "scheme", "stock_equal_ru_percent"]], on=["model", "scheme"], how="left")
    for row in daily.itertuples(index=False):
        rows.append({"frequency": "1d", "model": row.model, "scheme": row.scheme, "rows": row.rows, "qlike": row.stock_equal_qlike, "log_mse": row.stock_equal_log_mse, "ru_percent": row.stock_equal_ru_percent})
    frame = pd.DataFrame(rows)
    frame["Model"] = frame.model.map(MODEL_LABELS)
    frame["Scheme"] = frame.scheme.map(SCHEME_LABELS)
    frame["Frequency"] = frame.frequency.map(FREQUENCY_LABELS)
    frame = frame[["Model", "Scheme", "Frequency", "rows", "log_mse", "qlike", "ru_percent"]].sort_values(["Model", "Scheme", "Frequency"])
    frame.columns = ["Model", "Scheme", "Frequency", "Rows", "log MSE", "QLIKE", "RU (%)"]
    frame.to_csv(tables / "table_03_out_of_sample_performance.csv", index=False)
    return frame


def build_scheme_comparison_extension(table3: pd.DataFrame, output: Path) -> pd.DataFrame:
    """Compare completed training schemes across models, without refitting models.

    These are extensions to, not replacements for, the paper's OLS-only Figures
    7 and 8.  In particular, aggregate Table 3 QLIKE must not be presented as
    monthly or stock-quintile evidence.
    """
    models = ("HAR", "OLS", "XGBoost", "MLP", "LSTM")
    frequencies = ("10-min", "30-min", "60-min", "1-day")
    schemes = ("Single", "Universal", "Augmented")
    colors = {"Single": PALETTE["blue"], "Universal": PALETTE["orange"], "Augmented": PALETTE["green"]}
    frame = table3.loc[table3.Model.isin(models), ["Frequency", "Model", "Scheme", "QLIKE", "Rows"]].copy()
    if frame.duplicated(["Frequency", "Model", "Scheme"]).any():
        raise ValueError("Table 3 contains duplicate model/scheme/frequency results")
    frame.to_csv(output / "extension_scheme_qlike.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharey=True)
    width = 0.25
    x = np.arange(len(models))
    for axis, frequency in zip(axes.flat, frequencies, strict=True):
        part = frame.loc[frame.Frequency == frequency].set_index(["Model", "Scheme"])
        for index, scheme in enumerate(schemes):
            values = [part.loc[(model, scheme), "QLIKE"] if (model, scheme) in part.index else np.nan for model in models]
            axis.bar(x + (index - 1) * width, values, width, color=colors[scheme], label=scheme)
        axis.set_title(frequency)
        axis.set_xticks(x, models)
        axis.set_ylim(0, 0.8)
        axis.set_ylabel("Stock-equal QLIKE (lower is better)")
        axis.text(0.02, 0.97, "Absent bars = untested scheme", transform=axis.transAxes,
                  va="top", fontsize=7.5, color=PALETTE["gray"])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=3)
    fig.suptitle("Extension A. Training schemes across completed models (Table 3)", y=0.995)
    fig.tight_layout(rect=(0, 0.055, 1, 0.96))
    save_figure(fig, output, "extension_scheme_qlike")

    pivot = frame.pivot(index=["Frequency", "Model"], columns="Scheme", values="QLIKE")
    deltas = []
    for (frequency, model), row in pivot.iterrows():
        if pd.notna(row.get("Universal")) and pd.notna(row.get("Augmented")):
            deltas.append({"Frequency": frequency, "Model": model,
                           "Comparison": "Augmented − Universal",
                           "Delta QLIKE": float(row["Augmented"] - row["Universal"])})
        if pd.notna(row.get("Single")) and pd.notna(row.get("Universal")):
            deltas.append({"Frequency": frequency, "Model": model,
                           "Comparison": "Universal − Single",
                           "Delta QLIKE": float(row["Universal"] - row["Single"])})
    delta_frame = pd.DataFrame(deltas)
    delta_frame.to_csv(output / "extension_scheme_delta_qlike.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), sharey=True)
    for axis, frequency in zip(axes.flat, frequencies, strict=True):
        part = delta_frame.loc[(delta_frame.Frequency == frequency) &
                               (delta_frame.Comparison == "Augmented − Universal")].set_index("Model")
        values = [part.loc[model, "Delta QLIKE"] if model in part.index else np.nan for model in models]
        bars = axis.bar(models, values, color=[PALETTE["green"] if pd.notna(v) and v < 0 else PALETTE["orange"] for v in values])
        for bar, value in zip(bars, values, strict=True):
            if pd.notna(value):
                label = f"{value:+.4f}" if abs(value) < 0.001 else f"{value:+.3f}"
                inside_large_negative = value < -0.02
                axis.annotate(label, (bar.get_x() + bar.get_width() / 2, value),
                              xytext=(0, 4 if inside_large_negative or value >= 0 else -10),
                              textcoords="offset points", ha="center",
                              va="bottom" if inside_large_negative or value >= 0 else "top", fontsize=7.5)
        axis.axhline(0, color="#333333", linewidth=0.8)
        axis.set_title(frequency)
        axis.set_ylabel("QLIKE: Augmented − Universal")
        axis.set_ylim(-0.23, 0.045)
        axis.text(0.02, 0.95, "Negative = market input helps", transform=axis.transAxes,
                  va="top", fontsize=7.5, color=PALETTE["gray"])
    fig.suptitle("Extension B. Marginal effect of market-RV inputs by model (Table 3)", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(fig, output, "extension_augmented_minus_universal")
    return delta_frame


def build_table_4(root: Path, tables: Path) -> pd.DataFrame:
    frame = pd.read_csv(root / "table4_unseen_2021_expanded_60m/summary.csv")
    primary = frame.loc[frame.preprocessing == "causal_heldout"].copy()
    primary[["model_name", "scheme_name"]] = primary.model.str.rsplit("_", n=1, expand=True)
    primary["Model"] = primary.model_name.map(MODEL_LABELS)
    primary["Scheme"] = primary.scheme_name.map(SCHEME_LABELS).fillna(primary.scheme_name.str.title())
    primary.loc[primary.model == "ols_unseen", ["Model", "Scheme"]] = ["OLS", "Unseen-stock baseline"]
    primary = primary[["Model", "Scheme", "stocks", "stock_equal_log_mse", "stock_equal_qlike", "stock_equal_ru_percent"]]
    primary.columns = ["Model", "Scheme", "Stocks", "log MSE", "QLIKE", "RU (%)"]
    primary = primary.sort_values("QLIKE")
    primary.to_csv(tables / "table_04_unseen_stock_performance.csv", index=False)
    return primary


def build_table_5(current: Path, tables: Path) -> pd.DataFrame:
    frame = pd.read_csv(current / "intraday2daily_full/summary.csv")
    frame["Frequency"] = frame.task.map({"intraday10m2daily": "10-min", "intraday30m2daily": "30-min", "intraday60m2daily": "60-min"})
    frame["Model"] = frame.model.map(MODEL_LABELS)
    frame["Scheme"] = frame.scheme.map(SCHEME_LABELS)
    frame = frame[["Model", "Scheme", "Frequency", "rows", "stock_equal_log_mse", "stock_equal_qlike", "stock_equal_ru_percent"]]
    frame.columns = ["Model", "Scheme", "Predictor frequency", "Rows", "log MSE", "QLIKE", "RU (%)"]
    frame.to_csv(tables / "table_05_intraday2daily.csv", index=False)
    return frame


def build_table_6(current: Path, tables: Path) -> pd.DataFrame:
    frame = pd.read_csv(current / "nextday_robustness/summary.csv")
    task_labels = {"daily2daily": "Traditional daily", "intraday10m2daily": "10-min", "intraday30m2daily": "30-min", "intraday60m2daily": "60-min"}
    frame["Input"] = frame.task.map(task_labels)
    frame["Model"] = frame.model.map(MODEL_LABELS)
    frame["Scheme"] = frame.scheme.map(SCHEME_LABELS)
    frame = frame[["Model", "Scheme", "Input", "rows", "stock_equal_log_mse", "stock_equal_qlike", "stock_equal_ru_percent"]]
    frame.columns = ["Model", "Scheme", "Input", "Rows", "log MSE", "QLIKE", "RU (%)"]
    frame.to_csv(tables / "table_06_robustness.csv", index=False)
    return frame


def build_extreme_audit(root: Path, current: Path, output: Path, stats: dict) -> pd.DataFrame:
    fig2_bad = stats["fig2"].loc[stats["fig2"].zero_rv_stocks.idxmax()]
    fig7 = stats["fig7"]
    fig7_10 = fig7.loc[(fig7.frequency == "10m") & (fig7.period == "2024-10") & (fig7.comparison == "Univ − Single")].iloc[0]
    fig7_daily = fig7.loc[(fig7.frequency == "1d") & (fig7.period == "2026-03") & (fig7.comparison == "Aug − Single")].iloc[0]

    intraday_path = root / "intervals/year=2024/trade_date=2024-10-08/intervals.parquet"
    intraday = pd.read_parquet(intraday_path, columns=["ts_code", "horizon_minutes", "rv_1m", "amount_cny"])
    locked = intraday.loc[(intraday.ts_code == "600030.SH") & (intraday.horizon_minutes == 10)]
    locked_turnover = float(locked.amount_cny.sum())
    locked_rv = float(locked.rv_1m.sum())

    no_trade_amount = 0.0
    for date_value in ("2026-03-05", "2026-03-06", "2026-03-09", "2026-03-10"):
        path = root / f"intervals/year=2026/trade_date={date_value}/intervals.parquet"
        day = pd.read_parquet(path, columns=["ts_code", "horizon_minutes", "amount_cny"])
        no_trade_amount += float(day.loc[(day.ts_code == "600438.SH") & (day.horizon_minutes == 10), "amount_cny"].sum())

    daily_detail = pd.read_csv(current / "figures7_8_daily/figure_8_daily_stock_detail.csv")
    q3 = daily_detail.loc[daily_detail.quintile == 3]
    q3_full = -float(q3.single_minus_augmented.mean())
    q3_without = -float(q3.loc[q3.ts_code != "600438.SH", "single_minus_augmented"].mean())

    table5 = stats["table5"]
    ols30 = table5.loc[(table5.Model == "OLS") & (table5.Scheme == "Universal") & (table5["Predictor frequency"] == "30-min")].iloc[0]
    table6 = stats["table6"]
    worst6 = table6.loc[table6.QLIKE.idxmax()]
    table3 = stats["table3"]
    sarima10 = table3.loc[(table3.Model == "SARIMA") & (table3.Frequency == "10-min")].iloc[0]

    rows = [
        {
            "位置": "Figure 2",
            "原始极值": f"{pd.Timestamp(fig2_bad.trade_date):%Y-%m-%d}: p05={fig2_bad.p05:.2f}; 零RV股票={int(fig2_bad.zero_rv_stocks)}",
            "主要驱动": "延长休市后首个交易日有大量股票盘中价格不变；RV定义又不包含隔夜/开盘跳空。",
            "诊断": "市场微观结构与测量边界事件，不是文件损坏。",
            "处理": "保留原值；图上用off-scale三角标记，避免压扁其余时间序列。",
        },
        {
            "位置": "Figure 7, 10-min",
            "原始极值": f"2024-10 Univ−Single={fig7_10.delta_qlike:+.3f}",
            "主要驱动": f"600030.SH在2024-10-08成交{locked_turnover/1e9:.2f}十亿元，但10分钟RV总和仍为{locked_rv:.1f}；10月9日波动恢复。",
            "诊断": "锁价状态后发生机制切换，Single OLS外推到不合理的低log RV。这是真实模型尾部失败，不是缺失数据。",
            "处理": "计入损失；仅裁剪图上显示范围，并标注原始值。",
        },
        {
            "位置": "Figure 7/8, 1-day",
            "原始极值": f"2026-03 Aug−Single={fig7_daily.delta_qlike:+.3f}; Q3均值={q3_full:+.3f}",
            "主要驱动": f"600438.SH复牌前连续4个无交易日，期间成交额总和为{no_trade_amount:.0f}元。",
            "诊断": "停复牌样本资格问题：模型用被压到下限的历史去预测复牌后的非零目标。",
            "处理": f"标记为结构性数据敏感性。Figure 8同时显示股票中位数；排陠600438后，Q3 Aug−Single均值从{q3_full:+.3f}变为{q3_without:+.3f}。",
        },
        {
            "位置": "Table 3, 10-min SARIMA",
            "原始极值": f"QLIKE={sarima10.QLIKE:.3f}; log MSE={sarima10['log MSE']:.3f}",
            "主要驱动": "少数过低的方差预测使指数形式的QLIKE比率爆炸。",
            "诊断": "冻结规格下的真实预测失败，不是汇总错误。",
            "处理": "保留平均QLIKE，但必须与log MSE、股票中位数/P90与RU一起解读。",
        },
        {
            "位置": "Table 5, 30m→Daily OLS Universal",
            "原始极值": f"QLIKE={ols30.QLIKE:.3f}; log MSE={ols30['log MSE']:.3f}",
            "主要驱动": "最差样本包含停复牌和锁价后机制切换；无约束线性预测远低于已实现波动率。",
            "诊断": "结构性零值暴露与真实线性模型外推失败的混合。",
            "处理": "不做事后删除；分别报告均值、中位数/P90、log MSE和zero-history敏感性。",
        },
        {
            "位置": "Table 6",
            "原始极值": f"最差配置平均QLIKE={worst6.QLIKE:.3f} ({worst6.Input} {worst6.Model} {worst6.Scheme})",
            "主要驱动": "SHAR/HARQ线性形式在稀疏/零值历史附近会给出极低预测。",
            "诊断": "规格不稳定被QLIKE放大；目标本身是有限且已观测的。",
            "处理": "结论仍是当前协议下的日内稳健模型表现很差；应增加样本资格敏感性，不应静默winsorize损失。",
        },
    ]
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "extreme_value_audit.csv", index=False)
    return frame


def relative(path: Path, base: Path) -> str:
    return str(path.relative_to(base)).replace(" ", "%20")


def build_report(output: Path, root: Path, stats: dict) -> None:
    table3 = stats["table3"]
    leaders = table3.sort_values("QLIKE").groupby("Frequency", as_index=False).first()[["Frequency", "Model", "Scheme", "QLIKE", "RU (%)"]]
    table4 = stats["table4"]
    table5 = stats["table5"]
    table6 = stats["table6"]
    fig1 = stats["fig1"].groupby(["frequency", "metric"]).pairwise_correlation.mean().unstack()
    fig4 = stats["fig4"].groupby("frequency").stock_equal_adjusted_r_squared.agg(["mean", "std"])
    fig5 = stats["fig5"].sort_values("mean_adjusted_r_squared", ascending=False)
    interaction = stats["fig10_summary"].set_index("model")
    ablation = stats["fig12_ablation"].set_index("variant")
    lines = [
        "# 按原论文 Results 结构整理的详细实验图册",
        "",
        "> 生成日期：2026-09-17  ",
        "> A股固定81样本：2018-01-02至2026-08-28；主要滚动样本外期从2022-03开始。  ",
        "> 本图册按原论文 Figure 1–12 与 Table 1–6 排列，但只使用本项目已经冻结、验证的结果；没有用原文数字填补本项目缺口。",
        "",
        "## 阅读口径",
        "",
        "- 所有经验图均同时提供PNG、SVG与对应CSV；日历序列使用真实年月轴，日内序列使用A股真实交易时段。",
        "- QLIKE与log MSE均为股票等权汇总。Figure 7/8采用原文符号：`新方案 − 基准方案`，因此负值表示改善。",
        "- RU为无交易成本版本；因缺少历史bid/ask，RU-TC不伪造。Table 2的最后一列以固定81市场log RV替代原文VIX。",
        "- Figure 6和11是方法示意图，不承载估计量。Figure 12同时保留原文式OLS系数面板与本项目额外完成的LSTM重训消融。",
        "",
        "## Table 1：样本行业构成",
        "",
        md_table(stats["table1"], 0),
        "",
        f"固定样本含81只股票、{len(stats['table1'])}个行业。与原论文93只美股不同，本项目是完整覆盖期与流动性筛选后的A股固定池，因此行业分类不能与GICS数量直接对比。可复算数据：[CSV](tables/table_01_sample_composition.csv)。",
        "",
        "## Figure 1：收益率与实现波动率的横截面相关性",
        "",
        "![Figure 1](figure_01_pairwise_correlations.png)",
        "",
        "横轴为股票对Pearson相关系数，纵轴为密度，虚线是对应分布均值。与旧图不同，这里严格按原文比较`return`与`RV`，不再把Pearson和Spearman当成两组变量。",
        "",
        md_table(fig1.reset_index().rename(columns={"frequency": "Frequency", "RV": "Mean RV corr.", "return": "Mean return corr."}), 3),
        "",
        "与原论文不同，A股固定池中收益率相关性在四个频率均略高于RV相关性；差距随频率变长而缩小，60分钟几乎相同。因此Figure 1不支持原论文‘共同波动强于共同收益’的描述，不能与Figure 4的回归共同性概念混用。",
        "",
        "## Figure 2：日频RV时间序列",
        "",
        "![Figure 2](figure_02_daily_log_rv.png)",
        "",
        "蓝线是每日81股横截面均值，绿色/红色区间分别为25–75%与5–95%分位带。时间轴覆盖2018–2026。2020-02-03出现40只股票零RV：多只股票当日有成交但价格在盘中不变，结合隔夜跳空被排除的定义，更符合跌停锁价/测量边界效应，而不是文件损坏。原值保留在CSV中，图上以off-scale三角标注，避免把其余八年压扁。",
        "",
        "## Figure 3：日内波动形状",
        "",
        "![Figure 3](figure_03_diurnal_log_rv.png)",
        "",
        "按原文使用30分钟频率，并把slot编号替换为A股实际时段。样本呈显著开盘高、随后下降的形态，收盘没有恢复到开盘水平；因此不支持照搬原论文美股的reverse-J描述。",
        "",
        "## Figure 4 与 Table 2：月度共同性",
        "",
        "![Figure 4](figure_04_monthly_commonality.png)",
        "",
        md_table(stats["table2"], 3),
        "",
        f"104个共同月份中，10/30/60分钟与日频共同性均值分别为{fig4.loc['10m','mean']:.3f}、{fig4.loc['30m','mean']:.3f}、{fig4.loc['60m','mean']:.3f}、{fig4.loc['daily','mean']:.3f}；日频月度标准差{fig4.loc['daily','std']:.3f}，明显高于日内频率。结论是日内共同性更强且更稳定。原论文最后一列使用VIX；这里使用匹配频率的固定81市场log RV，含义相近但不完全相同。可复算数据：[CSV](tables/table_02_commonality_statistics.csv)。",
        "",
        "## Figure 5：半小时时段共同性",
        "",
        "![Figure 5](figure_05_slot_commonality.png)",
        "",
        f"最高共同性出现在{time_labels(30)[int(fig5.iloc[0].slot)]}（均值{fig5.iloc[0].mean_adjusted_r_squared:.3f}），收盘半小时为{fig5.loc[fig5.slot == 7, 'mean_adjusted_r_squared'].iloc[0]:.3f}。A股样本不呈现原论文‘越接近收盘共同性越高’的单调模式。误差棒是股票间标准差。",
        "",
        "## Figure 6：XGBoost机制示意",
        "",
        "![Figure 6](figure_06_tree_ensemble_schematic.png)",
        "",
        "该图对应原论文树集成示意：每棵树给出一个增量预测，最终预测为各树输出之和。它解释模型结构，不是性能证据。",
        "",
        "## Table 3：主预测结果",
        "",
        md_table(table3, 6),
        "",
        "表中所有数值均为各频率共同预测键上的股票等权汇总；因响应变量是log RV，MSE列明确写作log MSE。RU为无交易成本版本，缺少bid/ask历史时不伪造RU-TC。",
        "",
        md_table(leaders, 6),
        "",
        "冻结候选中，10分钟QLIKE由LSTM Universal最低；30分钟、60分钟与日频均由LSTM Augmented最低。30/60分钟的LSTM、MLP与XGBoost数值接近，结论应表述为‘LSTM领先冻结候选’，而不是宣称对所有树模型绝对占优。10分钟XGBoost未测试，Augmented LASSO没有可核验入口，均明确留空。可复算数据：[CSV](tables/table_03_out_of_sample_performance.csv)。",
        "",
        "## 扩展结果：其他模型的训练方案比较",
        "",
        "![其他模型三方案的QLIKE](extension_scheme_qlike.png)",
        "",
        "扩展图A直接读取Table 3的共同预测键、股票等权QLIKE；空柱表示该模型—频率下没有已验收方案，绝非零损失。HAR、OLS、XGBoost、MLP、LSTM的绝对值可以在各频率内部比较；不同频率的任务与样本不同，不把跨频率柱高解释为训练方案效应。LASSO缺Augmented且Single有极端尾部，SARIMA仅有Single，因此不放入同一幅比较图。[图表数据](extension_scheme_qlike.csv)。",
        "",
        "![加入市场RV的边际QLIKE差](extension_augmented_minus_universal.png)",
        "",
        "扩展图B固定模型与频率，计算`Augmented QLIKE − Universal QLIKE`；负值表示加入市场RV后损失降低。30/60分钟OLS和HAR改善较大，MLP并未改善，LSTM改善幅度较小；这说明市场增强的效果依赖模型，不能从OLS Figure 7/8推广到所有模型。该图使用全样本汇总值，不是月度轨迹或共同性五分位分析，也没有展示显著性检验。[差值数据](extension_scheme_delta_qlike.csv)。",
        "",
        "## Figure 7：训练方案的月度QLIKE差异",
        "",
        "![Figure 7](figure_07_ols_monthly_delta_qlike.png)",
        "",
        "四个面板与原文一一对应。虚线是各比较的原始时间均值；负值表示新方案更好。为避免单月QLIKE爆炸压扁其他月份，显示范围按面板主体分布确定，超出范围的原值用三角与数值标注，CSV仍保存未裁剪数值。A股样本中Universal相对Single并不持续改善，Augmented相对Universal的方向更稳定但仍存在显著月份异质性，不能概括成‘池化普遍有效’。",
        "",
        "## Figure 8：共同性五分位与模型改善",
        "",
        "![Figure 8](figure_08_ols_commonality_quintiles.png)",
        "",
        "Q1/Q5分别代表最低/最高20%共同性股票。柱形仍是原论文定义的股票均值，黑色菱形新增股票中位数；超出主体显示范围的均值用三角和原值标注。日频Q3的巨大均值几乎完全由复牌股600438.SH驱动，不能解释成共同性机制。其余频率也存在均值与中位数明显分离，因此原文预期的单调共同性关系在稳健口径下不成立。",
        "",
        "## Figure 9：为什么MLP/LSTM有效——敏感度",
        "",
        "![Figure 9](figure_09_model_sensitivity.png)",
        "",
        "图中左侧19个位置是前19个日频滞后，右侧四项是当日四个60分钟块；蓝线/橙线分别为个股/市场RV输入。纵轴为每个模型内部归一化的绝对局部敏感度，并非因果效应，也不能以曲线高度比较模型间预测准确度。OLS最依赖开盘个股RV；LSTM的权重更集中于个股通道与当日多个时段，而不是单独集中在收盘。",
        "",
        "## Figure 10：个股RV与市场RV是否存在交互",
        "",
        "![Figure 10](figure_10_own_market_interaction.png)",
        "",
        f"OLS的difference-in-differences为0；MLP与LSTM交互强度分别约为目标训练标准差的{interaction.loc['mlp','absolute_did_over_training_target_sd']:.2%}和{interaction.loc['lstm','absolute_did_over_training_target_sd']:.2%}。MLP曲线存在一定非平行，LSTM交互较弱。因此现有证据不支持把LSTM优势主要归因于强个股—市场交互。",
        "",
        "## Table 4：未见股票迁移",
        "",
        md_table(table4, 6),
        "",
        f"60分钟16股因果口径pilot中，最佳模型是{table4.iloc[0]['Model']} {table4.iloc[0]['Scheme']}（QLIKE={table4.iloc[0]['QLIKE']:.6f}，RU={table4.iloc[0]['RU (%)']:.4f}%）。它初步支持冻结神经网络可迁移到池外股票，但尚未覆盖10/30分钟和日频，不能称为完整复现原Table 4。可复算数据：[CSV](tables/table_04_unseen_stock_performance.csv)。",
        "",
        "## Figure 11：Intraday2Daily机制",
        "",
        "![Figure 11](figure_11_intraday2daily_schematic.png)",
        "",
        "传统方法把每个交易日压缩成一个日RV；Intraday2Daily保留同一天内部的时段RV，再预测下一交易日。该图说明信息粒度差异，不代表日内输入一定更优。",
        "",
        "## Table 5：Intraday2Daily结果",
        "",
        md_table(table5, 6),
        "",
        f"45个已定义候选中，最低QLIKE为{table5.QLIKE.min():.6f}，对应{table5.loc[table5.QLIKE.idxmin(),'Predictor frequency']} {table5.loc[table5.QLIKE.idxmin(),'Model']} {table5.loc[table5.QLIKE.idxmin(),'Scheme']}；最高RU为{table5['RU (%)'].max():.6f}%。LSTM在三个日内频率均领先，但HAR/OLS/LASSO的均值QLIKE受极端低预测尾部严重拖累，所以必须与log MSE、中位数和P90联合解释。Augmented LASSO没有可验证入口，因此保持缺行而不是填0。可复算数据：[CSV](tables/table_05_intraday2daily.csv)。",
        "",
        "## Table 6：SHAR/HARQ稳健性",
        "",
        md_table(table6, 6),
        "",
        f"24/24项均已完成。最佳QLIKE是{table6.QLIKE.min():.6f}（{table6.loc[table6.QLIKE.idxmin(),'Input']} {table6.loc[table6.QLIKE.idxmin(),'Model']} {table6.loc[table6.QLIKE.idxmin(),'Scheme']}）。与原文相反，日内SHAR/HARQ没有稳定优于传统日频输入，说明原论文结论在A股上不具备直接可迁移性。可复算数据：[CSV](tables/table_06_robustness.csv)。",
        "",
        "## Figure 12：开盘还是收盘更有预测价值",
        "",
        "![Figure 12](figure_12_time_of_day_value.png)",
        "",
        f"上图按原文形式报告30分钟OLS标准化系数及五窗标准差；下图是60分钟LSTM真正重训消融。移除开盘、收盘后的QLIKE恶化分别为{ablation.loc['drop_open60m','delta_qlike_vs_full']:.6f}与{ablation.loc['drop_close60m','delta_qlike_vs_full']:.6f}，开盘影响约为后者的{ablation.loc['drop_open60m','delta_qlike_vs_full']/ablation.loc['drop_close60m','delta_qlike_vs_full']:.1f}倍。因此本项目结论是开盘比收盘更有增量预测价值，与原论文美股结论相反。",
        "",
        "## 总结：可写入正文的主结论",
        "",
        "1. 固定81 A股样本的日内RV共同性显著高于日频，且月度波动更稳定。",
        "2. A股存在强开盘效应：波动、OLS时段系数与LSTM消融均不支持原论文的收盘主导。",
        "3. LSTM在冻结候选的下一block和Intraday2Daily任务中领先，但MLP/XGBoost在30/60分钟很接近。",
        "4. Universal与Augmented的收益依赖模型、频率和月份，不能写成普遍规律。",
        "5. 个股RV与市场RV交互在MLP中可见、在LSTM中较弱；神经网络优势不能仅靠强交互解释。",
        "6. Table 4仅完成60分钟16股pilot；RU-TC、10分钟XGBoost和Augmented LASSO仍是明确边界。",
        "",
        "## 极端值来源审计",
        "",
        md_table(stats["extreme_audit"], 3),
        "",
        "审计原则是：不为了美化图片删除真实模型损失；只对显示范围做裁剪并明确标注。真正需要新增的稳健性实验是`zero-history / suspension-resumption eligibility sensitivity`，而不是对QLIKE做事后winsorization。完整机器可读审计表：[CSV](extreme_value_audit.csv)。",
        "",
        "## 复现入口",
        "",
        "```bash",
        "MPLCONFIGDIR=/tmp/mpl-paper-results /Users/alanmxy/anaconda3/envs/ml311/bin/python scripts/build_paper_results_detailed.py",
        "```",
        "",
        "本图册只有这一份Markdown报告；表格CSV、图像与`manifest.json`保留用于复算和排版。",
        "",
        "## 参考文献",
        "",
        "以下沿用[开题报告](../../../docs/thesis/开题报告.md)的22条文献及编号；Patton（2011）的页码已据期刊与作者资料更正。部分新近文献的卷期页码在终稿前仍需逐条核验。",
        "",
        *[item for entry in proposal_references() for item in (entry, "")],
    ]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/research_v3_author"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/research_v3_author/paper_results_detailed"))
    args = parser.parse_args()
    root = args.root
    current = root / "reports_current"
    output = args.output
    tables = output / "tables"
    output.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    set_style()

    stats = {}
    stats["fig1"] = build_figure_1(root, current, output)
    stats["fig2"] = build_figure_2(current, output)
    stats["fig3"] = build_figure_3(current, output)
    stats["fig4"] = build_figure_4(current, output)
    stats["fig5"] = build_figure_5(current, output)
    build_figure_6(output)
    stats["fig7"] = build_figure_7(current, output)
    stats["fig8"] = build_figure_8(current, output)
    stats["fig9"] = build_figure_9(current, output)
    stats["fig10"], stats["fig10_summary"] = build_figure_10(current, output)
    build_figure_11(output)
    stats["fig12_coefficients"], stats["fig12_ablation"] = build_figure_12(current, output)
    stats["table1"] = build_table_1(root, tables)
    stats["table2"] = build_table_2(root, current, tables)
    stats["table3"] = build_table_3(current, tables)
    stats["scheme_extension"] = build_scheme_comparison_extension(stats["table3"], output)
    stats["table4"] = build_table_4(root, tables)
    stats["table5"] = build_table_5(current, tables)
    stats["table6"] = build_table_6(current, tables)
    stats["extreme_audit"] = build_extreme_audit(root, current, output, stats)
    build_report(output, root, stats)

    inputs = [
        Path(__file__).resolve().parents[1] / "docs/thesis/开题报告.md",
        current / "commonality/pairwise_correlations.csv",
        current / "figure2_daily_rv/daily_log_rv_cross_section.csv",
        current / "commonality/diurnal_log_rv.csv",
        current / "commonality_daily_intraday/monthly_commonality_panel.csv",
        current / "slot_commonality_corrected/slot_summary.csv",
        current / "commonality/ols_commonality_improvement.csv",
        current / "figure8_corrected/quintile_summary.csv",
        current / "figure8_corrected/stock_commonality_and_oos_qlike.csv",
        current / "figures7_8_daily/figure_8_daily_stock_detail.csv",
        current / "figures9_10/figure_9_importance_summary.csv",
        current / "figures9_10/figure_10_partial_dependence_by_window.csv",
        current / "figure12_nextday_ols/coefficient_summary.csv",
        current / "figure12_lstm_ablation/summary.csv",
        current / "intraday2daily_full/summary.csv",
        current / "nextday_robustness/summary.csv",
        root / "table4_unseen_2021_expanded_60m/summary.csv",
        root / "intervals/year=2024/trade_date=2024-10-08/intervals.parquet",
        root / "intervals/year=2026/trade_date=2026-03-05/intervals.parquet",
        root / "intervals/year=2026/trade_date=2026-03-06/intervals.parquet",
        root / "intervals/year=2026/trade_date=2026-03-09/intervals.parquet",
        root / "intervals/year=2026/trade_date=2026-03-10/intervals.parquet",
    ]
    manifest = {
        "artifact": "paper_results_detailed",
        "generated": "2026-09-17",
        "sample": {"universe": "fixed81", "start": "2018-01-02", "end": "2026-08-28"},
        "paper_structure": {"figures": list(range(1, 13)), "tables": list(range(1, 7))},
        "script_sha256": hash_file(Path(__file__)),
        "inputs": {str(path): hash_file(path) for path in inputs},
        "outputs": sorted(str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "figures": 12, "tables": 6, "files": len(manifest["outputs"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
