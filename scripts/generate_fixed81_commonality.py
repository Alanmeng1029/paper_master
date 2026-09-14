"""Paper-style fixed81 commonality and descriptive figures.

This never reads predictions to estimate commonality: it uses only the
canonical observation and inclusive market series at the same timestamp.  The
optional OLS panels are produced only when all three completed OLS schemes
exist for a frequency.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib
from xml.sax.saxutils import escape

import numpy as np
import polars as pl
from scipy.stats import rankdata

from intraday_volatility.evaluation import add_losses
from intraday_volatility.io import atomic_json


def adjusted_r_squared(y: np.ndarray, x: np.ndarray) -> tuple[float | None, str]:
    keep = np.isfinite(y) & np.isfinite(x)
    y, x = y[keep], x[keep]
    if len(y) < 3:
        return None, "insufficient_observations"
    centered_x, centered_y = x - x.mean(), y - y.mean()
    denominator = float(centered_x @ centered_x)
    total = float(centered_y @ centered_y)
    if denominator <= np.finfo(float).eps:
        return None, "constant_market"
    if total <= np.finfo(float).eps:
        return None, "constant_stock"
    residual = centered_y - centered_x * float((centered_x @ centered_y) / denominator)
    r2 = 1.0 - float(residual @ residual) / total
    return 1.0 - (1.0 - r2) * (len(y) - 1) / (len(y) - 2), "estimated"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def svg_line_chart(path: Path, title: str, series: dict[str, list[tuple[float, float]]], x_label: str, y_label: str) -> None:
    """Small dependency-free SVG chart, then macOS renders the PNG counterpart."""
    width, height, left, right, top, bottom = 1040, 560, 90, 30, 50, 80
    values = [(x, y) for points in series.values() for x, y in points if math.isfinite(y)]
    if not values:
        return
    xmin, xmax = min(x for x, _ in values), max(x for x, _ in values)
    ymin, ymax = min(y for _, y in values), max(y for _, y in values)
    if xmin == xmax: xmin, xmax = xmin - .5, xmax + .5
    if ymin == ymax: ymin, ymax = ymin - .05, ymax + .05
    margin = max((ymax - ymin) * .08, .01); ymin -= margin; ymax += margin
    sx = lambda x: left + (x - xmin) / (xmax - xmin) * (width - left - right)
    sy = lambda y: height - bottom - (y - ymin) / (ymax - ymin) * (height - top - bottom)
    colours = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
    nodes = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{left}" y="28" font-family="Arial" font-size="20">{escape(title)}</text>',
             f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#222"/>',
             f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#222"/>']
    for tick in np.linspace(ymin, ymax, 6):
        y = sy(float(tick)); nodes += [f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#ddd"/>',
            f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{tick:.3f}</text>']
    for tick in np.linspace(xmin, xmax, min(7, max(2, int(xmax - xmin + 1)))):
        x = sx(float(tick)); nodes += [f'<line x1="{x:.1f}" y1="{height-bottom}" x2="{x:.1f}" y2="{height-bottom+5}" stroke="#222"/>',
            f'<text x="{x:.1f}" y="{height-bottom+22}" text-anchor="middle" font-family="Arial" font-size="12">{tick:.0f}</text>']
    for index, (name, points) in enumerate(series.items()):
        points = [(x, y) for x, y in points if math.isfinite(y)]
        if not points: continue
        d = " ".join(("M" if i == 0 else "L") + f" {sx(x):.1f} {sy(y):.1f}" for i, (x, y) in enumerate(points))
        colour = colours[index % len(colours)]
        nodes += [f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="2"/>',
                  f'<text x="{width-right-4}" y="{top+20+index*18}" text-anchor="end" fill="{colour}" font-family="Arial" font-size="12">{escape(name)}</text>']
    nodes += [f'<text x="{(left + width-right)/2}" y="{height-20}" text-anchor="middle" font-family="Arial" font-size="14">{escape(x_label)}</text>',
              f'<text transform="translate(20 {(top+height-bottom)/2}) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="14">{escape(y_label)}</text>', '</svg>']
    path.write_text("\n".join(nodes), encoding="utf-8")
    write_png_line_chart(path.with_suffix(".png"), width, height, left, right, top, bottom, series, xmin, xmax, ymin, ymax)


def write_png_line_chart(path: Path, width: int, height: int, left: int, right: int, top: int, bottom: int,
                         series: dict[str, list[tuple[float, float]]], xmin: float, xmax: float, ymin: float, ymax: float) -> None:
    """Minimal dependency-free PNG companion for the vector publication figure."""
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    image[height-bottom:height-bottom+1, left:width-right] = (34, 34, 34)
    image[top:height-bottom, left:left+1] = (34, 34, 34)
    sx = lambda x: int(round(left + (x-xmin)/(xmax-xmin)*(width-left-right)))
    sy = lambda y: int(round(height-bottom - (y-ymin)/(ymax-ymin)*(height-top-bottom)))
    colours = [(31,119,180), (214,39,40), (44,160,44), (148,103,189), (255,127,14), (23,190,207)]
    def segment(x0: int, y0: int, x1: int, y1: int, colour: tuple[int, int, int]) -> None:
        steps=max(abs(x1-x0),abs(y1-y0),1)
        xs=np.rint(np.linspace(x0,x1,steps+1)).astype(int); ys=np.rint(np.linspace(y0,y1,steps+1)).astype(int)
        valid=(xs>=0)&(xs<width)&(ys>=0)&(ys<height)
        image[ys[valid],xs[valid]]=colour
    for index, points in enumerate(series.values()):
        points=[(sx(x),sy(y)) for x,y in points if math.isfinite(y)]
        for (x0,y0),(x1,y1) in zip(points,points[1:]): segment(x0,y0,x1,y1,colours[index % len(colours)])
    raw=b''.join(b'\0'+image[row].tobytes() for row in range(height))
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack('>I',len(payload))+kind+payload+struct.pack('>I',zlib.crc32(kind+payload)&0xffffffff)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',width,height,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw,9))+chunk(b'IEND',b''))


def observation_frame(root: Path, horizon: int) -> pl.DataFrame:
    directory = root / "observations_fixed81_zero_flags" / f"horizon={horizon}"
    market_path = directory / "market_observations.parquet"
    stocks = sorted(directory.glob("stock=*/observations.parquet"))
    if not market_path.is_file() or not stocks:
        raise FileNotFoundError(f"fixed81 observations are unavailable for horizon={horizon}")
    market = pl.read_parquet(market_path).select("trade_date", "slot", "market_log_rv")
    frames = [pl.read_parquet(path, columns=["trade_date", "slot", "ts_code", "session", "time_block", "log_rv", "rv_zero_before_clip"])
              for path in stocks]
    return pl.concat(frames).join(market, on=["trade_date", "slot"], how="inner", validate="m:1")


def commonality_rows(frame: pl.DataFrame, horizon: int, sensitivity: bool) -> list[dict]:
    use = frame.filter(~pl.col("rv_zero_before_clip")) if sensitivity else frame
    use = use.with_columns(pl.col("trade_date").dt.strftime("%Y-%m").alias("month"))
    rows: list[dict] = []
    for (month, code), group in use.group_by(["month", "ts_code"]):
        value, status = adjusted_r_squared(group["log_rv"].to_numpy(), group["market_log_rv"].to_numpy())
        rows.append({"horizon_minutes": horizon, "sample": "origin_nonzero" if sensitivity else "complete_observation",
                     "aggregation": "month", "period": month, "ts_code": code, "n": group.height,
                     "adjusted_r_squared": value, "status": status})
    for (session, block), group in use.group_by(["session", "time_block"]):
        value, status = adjusted_r_squared(group["log_rv"].to_numpy(), group["market_log_rv"].to_numpy())
        rows.append({"horizon_minutes": horizon, "sample": "origin_nonzero" if sensitivity else "complete_observation",
                     "aggregation": "slot", "period": f"{session}-{block}", "ts_code": "__stock_equal__", "n": group.height,
                     "adjusted_r_squared": value, "status": status})
    return rows


def descriptive_rows(frame: pl.DataFrame, horizon: int) -> tuple[list[dict], list[dict]]:
    diurnal, correlations = [], []
    for (session, block), group in frame.group_by(["session", "time_block"]):
        values = group["log_rv"].to_numpy()
        diurnal.append({"horizon_minutes": horizon, "session": session, "time_block": block, "slot": int(group["slot"][0]),
                         "mean_log_rv": float(np.mean(values)), "p05": float(np.quantile(values, .05)),
                         "p25": float(np.quantile(values, .25)), "p75": float(np.quantile(values, .75)), "p95": float(np.quantile(values, .95)), "n": len(values)})
    pivot = frame.pivot(on="ts_code", index=["trade_date", "slot"], values="log_rv", aggregate_function="first").sort(["trade_date", "slot"])
    values = pivot.select(pl.exclude(["trade_date", "slot"])).to_numpy()
    pearson = np.corrcoef(values, rowvar=False)
    ranked = np.apply_along_axis(rankdata, 0, values)
    spearman = np.corrcoef(ranked, rowvar=False)
    codes = [c for c in pivot.columns if c not in ("trade_date", "slot")]
    for left in range(len(codes)):
        for right in range(left + 1, len(codes)):
            correlations.append({"horizon_minutes": horizon, "left": codes[left], "right": codes[right],
                                 "pearson": float(pearson[left, right]), "spearman": float(spearman[left, right])})
    return diurnal, correlations


def ols_rows(root: Path, horizon: int, commonality: list[dict]) -> list[dict]:
    runs = root / "experiments_fixed81_zero_filtered" / f"horizon={horizon}" / "model=ols"
    paths = {scheme: runs / f"scheme={scheme}" / "predictions.parquet" for scheme in ("single", "universal", "augmented")}
    if not all(path.is_file() for path in paths.values()):
        return []
    frames = {scheme: add_losses(pl.read_parquet(path)) for scheme, path in paths.items()}
    keys = ["trade_date", "ts_code", "session", "time_block"]
    joined = frames["single"].select(keys + ["qlike"]).rename({"qlike": "single"})
    for scheme in ("universal", "augmented"):
        joined = joined.join(frames[scheme].select(keys + ["qlike"]).rename({"qlike": scheme}), on=keys, how="inner", validate="1:1")
    monthly = (joined.with_columns(pl.col("trade_date").dt.strftime("%Y-%m").alias("month"))
               .group_by(["month", "ts_code"]).agg(pl.col(["single", "universal", "augmented"]).mean()))
    per_stock_commonality: dict[str, list[float]] = {}
    for row in commonality:
        if row["horizon_minutes"] == horizon and row["sample"] == "complete_observation" and row["aggregation"] == "month" and row["status"] == "estimated":
            per_stock_commonality.setdefault(row["ts_code"], []).append(row["adjusted_r_squared"])
    average_commonality = {code: float(np.mean(values)) for code, values in per_stock_commonality.items()}
    per_stock = (monthly.group_by("ts_code").agg(pl.col(["single", "universal", "augmented"]).mean())
                 .with_columns((pl.col("single") - pl.col("universal")).alias("single_minus_universal"),
                               (pl.col("universal") - pl.col("augmented")).alias("universal_minus_augmented"),
                               (pl.col("single") - pl.col("augmented")).alias("single_minus_augmented")))
    ranked = per_stock.with_columns(pl.col("ts_code").replace_strict(average_commonality, default=None).alias("commonality"))
    valid = ranked.filter(pl.col("commonality").is_not_null())
    if valid.height:
        valid = valid.with_columns((pl.col("commonality").rank("ordinal") * 5 / valid.height).ceil().clip(1, 5).cast(pl.Int64).alias("quintile"))
    output=[]
    for row in monthly.group_by("month").agg(pl.col(["single", "universal", "augmented"]).mean()).sort("month").iter_rows(named=True):
        output.extend({"horizon_minutes":horizon,"kind":"monthly_delta","period":row["month"],"group":name,"value":float(row[left]-row[right])}
                      for name,left,right in (("single_minus_universal","single","universal"),("universal_minus_augmented","universal","augmented"),("single_minus_augmented","single","augmented")))
    for row in valid.group_by("quintile").agg(pl.col(["single_minus_universal","universal_minus_augmented","single_minus_augmented"]).mean()).sort("quintile").iter_rows(named=True):
        output.extend({"horizon_minutes":horizon,"kind":"commonality_quintile","period":str(row["quintile"]),"group":name,"value":float(row[name])}
                      for name in ("single_minus_universal","universal_minus_augmented","single_minus_augmented"))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/research_v3_author"))
    parser.add_argument("--horizons", type=int, nargs="+", default=[10, 30, 60])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / "reports_current" / "commonality"
    output.mkdir(parents=True, exist_ok=True)
    commonality: list[dict] = []; diurnal: list[dict] = []; correlations: list[dict] = []; ols: list[dict] = []
    fingerprints = {}
    for horizon in args.horizons:
        frame = observation_frame(args.root, horizon)
        commonality.extend(commonality_rows(frame, horizon, False)); commonality.extend(commonality_rows(frame, horizon, True))
        local_diurnal, local_correlations = descriptive_rows(frame, horizon)
        diurnal.extend(local_diurnal); correlations.extend(local_correlations)
        ols.extend(ols_rows(args.root, horizon, commonality))
        directory = args.root / "observations_fixed81_zero_flags" / f"horizon={horizon}"
        fingerprints[str(directory / "manifest.json")] = hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
    for path in (args.root / "reference/fixed_universe/members.parquet", args.root / "reference/instruments.parquet"):
        fingerprints[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_csv(output / "commonality_regressions.csv", commonality)
    estimated = [row for row in commonality if row["status"] == "estimated"]
    summary=[]
    for horizon in args.horizons:
        for sample in ("complete_observation", "origin_nonzero"):
            rows=[r for r in estimated if r["horizon_minutes"]==horizon and r["sample"]==sample and r["aggregation"]=="month"]
            values=np.array([r["adjusted_r_squared"] for r in rows],dtype=float)
            summary.append({"horizon_minutes":horizon,"sample":sample,"monthly_stock_regressions":len(rows),
                            "mean_adjusted_r_squared":float(values.mean()) if len(values) else None,
                            "std_adjusted_r_squared":float(values.std(ddof=1)) if len(values)>1 else None})
    write_csv(output / "commonality_summary.csv", summary); write_csv(output / "diurnal_log_rv.csv", diurnal); write_csv(output / "pairwise_correlations.csv", correlations)
    if ols: write_csv(output / "ols_commonality_improvement.csv", ols)
    members=pl.read_parquet(args.root / "reference/fixed_universe/members.parquet").select("ts_code")
    instruments=pl.read_parquet(args.root / "reference/instruments.parquet",columns=["ts_code","industry"])
    sectors=(members.join(instruments,on="ts_code",how="left").with_columns(pl.col("industry").fill_null("unclassified"))
             .group_by("industry").len().sort(["len","industry"],descending=[True,False]))
    write_csv(output / "table_1_sector_composition.csv", [{"industry":row["industry"],"stocks":row["len"]} for row in sectors.iter_rows(named=True)])
    month_series={}
    for horizon in args.horizons:
        rows=[r for r in estimated if r["horizon_minutes"]==horizon and r["sample"]=="complete_observation" and r["aggregation"]=="month"]
        grouped={period:[] for period in sorted({r["period"] for r in rows})}
        for row in rows: grouped[row["period"]].append(row["adjusted_r_squared"])
        month_series[f"{horizon}-min"]=[(index,float(np.mean(values))) for index,values in enumerate(grouped.values())]
    svg_line_chart(output / "figure_4_monthly_commonality.svg", "Monthly intraday commonality", month_series, "month index", "stock-equal adjusted R²")
    slot_series={}
    for horizon in args.horizons:
        rows=[r for r in estimated if r["horizon_minutes"]==horizon and r["sample"]=="complete_observation" and r["aggregation"]=="slot"]
        slot_series[f"{horizon}-min"]=[(index,row["adjusted_r_squared"]) for index,row in enumerate(sorted(rows,key=lambda r:r["period"]))]
    svg_line_chart(output / "figure_5_slot_commonality.svg", "Intraday commonality by slot", slot_series, "trading slot", "adjusted R²")
    rv_series={}
    for horizon in args.horizons:
        rows=sorted([r for r in diurnal if r["horizon_minutes"]==horizon],key=lambda r:r["slot"])
        rv_series[f"{horizon}-min mean"]=[(row["slot"],row["mean_log_rv"]) for row in rows]
    svg_line_chart(output / "figure_3_diurnal_rv.svg", "Diurnal log realised volatility", rv_series, "trading slot", "mean log RV")
    if ols:
        series={}
        for group in ("single_minus_universal","universal_minus_augmented","single_minus_augmented"):
            rows=[r for r in ols if r["kind"]=="monthly_delta" and r["group"]==group]
            series[group]=[(index,row["value"]) for index,row in enumerate(rows)]
        svg_line_chart(output / "figure_7_ols_monthly_delta_qlike.svg", "OLS monthly QLIKE improvements", series, "month index", "QLIKE reduction")
        series={}
        for group in ("single_minus_universal","universal_minus_augmented","single_minus_augmented"):
            rows=sorted([r for r in ols if r["kind"]=="commonality_quintile" and r["group"]==group],key=lambda r:r["period"])
            series[group]=[(float(row["period"]),row["value"]) for row in rows]
        svg_line_chart(output / "figure_8_ols_commonality_quintiles.svg", "OLS improvements by commonality quintile", series, "commonality quintile", "QLIKE reduction")
    atomic_json({"asset":"fixed81_commonality_and_descriptive_figures","horizons":args.horizons,
                 "commonality":"inclusive equal-weight market; adjusted R²; complete observations plus origin-nonzero sensitivity",
                 "inputs":fingerprints,"script_hash":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 "outputs":[path.name for path in sorted(output.iterdir())]}, output / "manifest.json")
    (output / "REPORT.md").write_text("# Fixed81 commonality and descriptive figures\n\n"
        "Commonality is the stock-level adjusted R² from contemporaneous log RV on the inclusive fixed81 market log RV. "
        "The primary series uses complete observations; the origin-nonzero series is a sensitivity check and does not use forecast labels. "
        "CSV files are the reproducible plot inputs. OLS improvement figures appear only after all three OLS schemes for a frequency are complete.\n", encoding="utf-8")
    print(json.dumps({"output":str(output),"horizons":args.horizons,"commonality_rows":len(commonality)}))


if __name__ == "__main__":
    main()
