"""Render publication PNG/SVG figures from fixed81 reproducible CSV inputs.

Use the project's ``ml311`` environment, which supplies matplotlib; this
script deliberately keeps figure rendering separate from numerical estimation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from intraday_volatility.io import atomic_json


def save(figure, output: Path, name: str) -> None:
    for suffix in ("png", "svg"):
        figure.savefig(output / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(figure)


def monthly_dates(periods: list[str]) -> list[date]:
    """Map the reproducible YYYY-MM keys to their calendar-month start."""
    return [date.fromisoformat(f"{period}-01") for period in periods]


def format_month_axis(axis) -> None:
    axis.xaxis.set_major_locator(mdates.MonthLocator(interval=12))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for label in axis.get_xticklabels():
        label.set_rotation(35)
        label.set_horizontalalignment("right")


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,default=Path("artifacts/research_v3_author/reports_current/commonality"))
    args=parser.parse_args(); output=args.input
    common=pl.read_csv(output/"commonality_regressions.csv")
    diurnal=pl.read_csv(output/"diurnal_log_rv.csv")
    corr=pl.read_csv(output/"pairwise_correlations.csv")
    horizons=sorted(common["horizon_minutes"].unique().to_list())

    figure,axis=plt.subplots(figsize=(10,4.7))
    for horizon in horizons:
        rows=(common.filter((pl.col("horizon_minutes")==horizon)&(pl.col("sample")=="complete_observation")&
                            (pl.col("aggregation")=="month")&(pl.col("status")=="estimated"))
              .group_by("period").agg(pl.col("adjusted_r_squared").mean()).sort("period"))
        axis.plot(monthly_dates(rows["period"].to_list()),rows["adjusted_r_squared"],label=f"{horizon}-min")
    axis.set(title="Monthly commonality",xlabel="Calendar month",ylabel="Stock-equal adjusted R²"); format_month_axis(axis); axis.legend(); axis.grid(alpha=.25); save(figure,output,"figure_4_monthly_commonality")

    figure,axis=plt.subplots(figsize=(10,4.7))
    for horizon in horizons:
        rows=(common.filter((pl.col("horizon_minutes")==horizon)&(pl.col("sample")=="complete_observation")&
                            (pl.col("aggregation")=="slot")&(pl.col("status")=="estimated"))
              .sort("period"))
        axis.plot(range(len(rows)),rows["adjusted_r_squared"],marker="o",label=f"{horizon}-min")
    axis.set(title="Intraday commonality by slot",xlabel="Trading slot",ylabel="Adjusted R²"); axis.legend(); axis.grid(alpha=.25); save(figure,output,"figure_5_slot_commonality")

    figure,axis=plt.subplots(figsize=(10,4.7))
    for horizon in horizons:
        rows=diurnal.filter(pl.col("horizon_minutes")==horizon).sort("slot")
        axis.plot(rows["slot"],rows["mean_log_rv"],marker="o",label=f"{horizon}-min")
        axis.fill_between(rows["slot"],rows["p25"],rows["p75"],alpha=.12)
    axis.set(title="Diurnal log realised volatility",xlabel="Trading slot",ylabel="log RV"); axis.legend(); axis.grid(alpha=.25); save(figure,output,"figure_3_diurnal_rv")

    figure,axes=plt.subplots(1,len(horizons),figsize=(4.2*len(horizons),3.9),sharey=True)
    axes=np.atleast_1d(axes)
    for axis,horizon in zip(axes,horizons,strict=True):
        rows=corr.filter(pl.col("horizon_minutes")==horizon)
        axis.hist(rows["pearson"],bins=30,alpha=.58,label="Pearson")
        axis.hist(rows["spearman"],bins=30,alpha=.58,label="Spearman")
        axis.set(title=f"{horizon}-min",xlabel="Pairwise correlation"); axis.grid(alpha=.2)
    axes[0].set_ylabel("Pair count"); axes[-1].legend(); figure.suptitle("Pairwise correlations of fixed81 log RV"); save(figure,output,"figure_1_pairwise_correlations")

    path=output/"ols_commonality_improvement.csv"
    if path.is_file():
        ols=pl.read_csv(path)
        for kind,name,title,xlabel in (("monthly_delta","figure_7_ols_monthly_delta_qlike","OLS monthly QLIKE improvements","Calendar month"),
                                       ("commonality_quintile","figure_8_ols_commonality_quintiles","OLS improvements by commonality quintile","Commonality quintile")):
            figure,axis=plt.subplots(figsize=(10,4.7))
            for horizon in sorted(ols["horizon_minutes"].unique().to_list()):
                for group in sorted(ols["group"].unique().to_list()):
                    rows=ols.filter((pl.col("horizon_minutes")==horizon)&(pl.col("kind")==kind)&(pl.col("group")==group)).sort("period")
                    if rows.height:
                        x = monthly_dates(rows["period"].to_list()) if kind == "monthly_delta" else range(1, rows.height + 1)
                        axis.plot(x,rows["value"],marker="o",label=f"{horizon}-min {group}")
            axis.axhline(0,color="black",linewidth=.8); axis.set(title=title,xlabel=xlabel,ylabel="QLIKE reduction")
            if kind == "monthly_delta": format_month_axis(axis)
            axis.legend(fontsize=8,ncol=2); axis.grid(alpha=.25); save(figure,output,name)
    manifest=json.loads((output/"manifest.json").read_text())
    manifest["renderer"]={"library":"matplotlib","script_hash":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest["outputs"]=sorted(path.name for path in output.iterdir() if path.is_file())
    atomic_json(manifest,output/"manifest.json")


if __name__=="__main__":
    main()
