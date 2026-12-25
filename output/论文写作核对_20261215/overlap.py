"""Check stock-level results in both runs, and export descriptive overlap by horizon."""

import csv
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
dirs = {
    30: Path("output/行业核心实验/现有预测稳健性复核"),
    60: Path("output/60分钟行业扩展/全量结果"),
}
colab = Path("artifacts/research_v3_author/postdefense_colab_v2/reports")


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(name, data):
    with (here / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


coverage = read(colab / "coverage.csv")
assert (
    len(coverage)
    == len(
        {
            (r["pool"], r["horizon"], r["model"], r["scheme"], r["window"])
            for r in coverage
        }
    )
    == 330
)
assert all(r["status"] == "completed" for r in coverage)
scores = {}
for r in read(colab / "per_stock.csv"):
    key = (int(r["pool"]), int(r["horizon"]), r["model"], r["scheme"])
    d = scores.setdefault(key, {})
    assert r["ts_code"] not in d
    d[r["ts_code"]] = r
assert len(scores) == len(read(colab / "summary.csv")) == 66
for r in read(colab / "summary.csv"):
    key = (int(r["pool"]), int(r["horizon"]), r["model"], r["scheme"])
    d = scores[key]
    assert len(d) == key[0] and sum(int(a["rows"]) for a in d.values()) == int(
        r["rows"]
    )
    for t in ["qlike", "log_mse"]:
        assert abs(mean(float(a[t]) for a in d.values()) - float(r[t])) < 1e-12

out = {}
for h, path in dirs.items():
    for m in ["ols", "lstm"]:
        orig = {
            r["ts_code"]: r
            for r in read(path / "stock_improvements.csv")
            if r["comparison"] == f"{h}m_{m}_B_D_s42"
        }
        assert len(orig) == 69
        for s, a in orig.items():
            b = out.setdefault(
                s, {"ts_code": s, "industry": a["industry"], "market": a["market"]}
            )
            assert b["industry"] == a["industry"] and b["market"] == a["market"]
            b[f"{m}_frozen_B_D_{h}"] = float(a["qlike"])
            for x, y in [("B", "I"), ("I", "IK"), ("K", "IK"), ("B", "IK"), ("I", "K")]:
                u, w = [scores[69, h, m, scheme][s] for scheme in (x, y)]
                assert u["rows"] == w["rows"] == a["rows"]
                b[f"{m}_v2_{x}_{y}_{h}"] = float(u["qlike"]) - float(w["qlike"])
            if m == "ols":
                assert abs(b[f"{m}_v2_B_I_{h}"] - float(a["qlike"])) < 1e-9
assert len(out) == 69
ind = sorted({a["industry"] for a in out.values()})
assert len(ind) == 15
sectors, summary = [], []
cols = list(next(iter(out.values())))[3:]
for g in ind:
    members = [r for r in out.values() if r["industry"] == g]
    sectors.append(
        {
            "industry": g,
            "stocks": len(members),
            **{c: mean(r[c] for r in members) for c in cols},
        }
    )
for c in cols:
    if not c.endswith("_30"):
        continue
    row = {"comparison": c[:-3]}
    keys = [c, c[:-2] + "60"]
    for h, key in zip((30, 60), keys):
        row[f"gain_{h}"] = mean(r[key] for r in out.values())
        row[f"positive_stocks_{h}"] = sum(r[key] > 0 for r in out.values())
        row[f"positive_industries_{h}"] = sum(r[key] > 0 for r in sectors)
    row["positive_stocks_both"] = sum(
        all(r[key] > 0 for key in keys) for r in out.values()
    )
    row["positive_industries_both"] = sum(
        all(r[key] > 0 for key in keys) for r in sectors
    )
    summary.append(row)
write("overlap.csv", summary)
write("stocks.csv", list(out.values()))
write("industries.csv", sectors)
