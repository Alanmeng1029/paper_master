"""Plot the frozen top-six next-block candidates at each intraday horizon."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path("artifacts/research_v3_author/reports_current")
OUTPUT = ROOT / "results_summary"
HORIZONS = (10, 30, 60)
COLORS = {
    "lstm": "#1f77b4",
    "mlp": "#ff7f0e",
    "xgboost": "#2ca02c",
    "ols": "#9467bd",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    panels: dict[int, list[dict]] = {}
    inputs: dict[str, str] = {}
    rows: list[dict] = []
    for horizon in HORIZONS:
        source = ROOT / f"horizon={horizon}" / "summary.json"
        inputs[str(source)] = sha256(source)
        ranked = sorted(json.loads(source.read_text()), key=lambda item: item["qlike"])
        panels[horizon] = ranked[:6]
        for rank, item in enumerate(ranked[:6], start=1):
            rows.append(
                {
                    "horizon_minutes": horizon,
                    "rank": rank,
                    "candidate": item["candidate"],
                    "qlike": item["qlike"],
                    "log_mse": item["log_mse"],
                    "ru_percent": item["ru_percent"],
                }
            )

    csv_path = OUTPUT / "next_block_top6.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9})
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.4), constrained_layout=True)
    for axis, horizon in zip(axes, HORIZONS):
        data = list(reversed(panels[horizon]))
        labels = [item["candidate"].replace("_", " ") for item in data]
        values = [item["qlike"] for item in data]
        colors = [COLORS[item["candidate"].split("_", 1)[0]] for item in data]
        bars = axis.barh(labels, values, color=colors)
        axis.set_title(f"{horizon}-minute next block")
        axis.set_xlabel("Stock-equal QLIKE (lower is better)")
        axis.grid(axis="x", alpha=0.25, linewidth=0.7)
        axis.set_axisbelow(True)
        pad = max(values) * 0.015
        for bar, value in zip(bars, values):
            axis.text(value + pad, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center")
        axis.set_xlim(0, max(values) * 1.18)

    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in COLORS.values()]
    fig.legend(handles, [name.upper() for name in COLORS], loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("Frozen fixed-81 candidate comparison", fontsize=13)
    png = OUTPUT / "next_block_top6.png"
    svg = OUTPUT / "next_block_top6.svg"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)

    manifest = {
        "description": "Top six frozen candidates by QLIKE at each next-block horizon",
        "selection": "six lowest stock-equal QLIKE values per horizon; no post-hoc row deletion",
        "inputs": inputs,
        "outputs": {str(path): sha256(path) for path in (csv_path, png, svg)},
        "script_sha256": sha256(Path(__file__)),
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "output": str(OUTPUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
