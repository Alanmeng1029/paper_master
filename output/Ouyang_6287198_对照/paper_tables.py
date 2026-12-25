"""Extract published table cells and the constituent list from the supplied PDF."""

from pathlib import Path
import csv, re, hashlib, sys
import fitz

out = Path(__file__).resolve().parent
pdf = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path.home() / "Downloads/ssrn-6287198.pdf"
)
assert (
    hashlib.sha256(pdf.read_bytes()).hexdigest()
    == "7cfd3beb0fe949fbd66e3b3f4ce00eb7850639cb31148fd37397818671b8e9a2"
)
doc = fitz.open(pdf)


def save(name, rows):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


scores = []
for page in range(25, 30):
    for line in doc[page - 1].get_text(sort=True).splitlines():
        if match := re.search(r"Table ([2-5]):", line):
            h = [10, 30, 60, 240][int(match[1]) - 2]
        if not re.search(r"(Single|Universal|Augmented|Cluster)\*?\s+0\.", line):
            continue
        parts = line.split()
        if len(parts) == 8:
            model = parts.pop(0)
        assert len(parts) == 7
        scheme, *values = parts
        assert len(values) == 6 and all(re.fullmatch(r"\d\.\d{4}", s) for s in values)
        scores.append(
            dict(
                pdf_page=page,
                minutes=h,
                model=model,
                scheme=scheme.rstrip("*"),
                in_mcs=scheme.endswith("*"),
                **dict(zip(["qlike", "ru", "ru_tc", "mse", "mae", "r2"], values)),
            )
        )
assert (
    len({(r["minutes"], r["model"], r["scheme"]) for r in scores}) == len(scores) == 176
)
save("paper_results.csv", scores)
for h in [10, 30, 60, 240]:
    data = {
        (r["model"], r["scheme"]): float(r["qlike"])
        for r in scores
        if r["minutes"] == h
    }
    print(
        h,
        min(data.items(), key=lambda r: r[1]),
        sum(
            data[m, "Cluster"] < data[m, "Augmented"] for m, s in data if s == "Cluster"
        ),
    )
    for m1, s1, m2, s2 in [
        ("LSTM", "Augmented", "LSTM", "Cluster"),
        ("GRU", "Cluster", "MSA-GRU", "Cluster"),
        ("MSA-GRU", "Augmented", "MSA-GRU", "Cluster"),
        ("XGB", "Single", "XGB", "Universal"),
        ("GRU", "Augmented", "MSA-GRU", "Augmented"),
    ]:
        print(m1, s1, m2, s2, round(100 * (1 - data[m2, s2] / data[m1, s1]), 3))
sectors = {}
for line in doc[39].get_text(sort=True).splitlines():
    if match := re.match(r"^\s*([A-Za-z ]+?)\s+(\d+)\s+(?:SH|SZ)\.", line):
        sector = match[1]
        sectors[sector] = [int(match[2]), []]
    for ex, num in re.findall(r"(SH|SZ)\.(\d{6})", line):
        sectors[sector][1].append(num + "." + ex)
assert len(sectors) == 11 and all(
    size == len(codes) for size, codes in sectors.values()
)
with open(
    "artifacts/research_v3_author/industry_core_frozen_v1/classification.csv"
) as f:
    pool = {r["ts_code"]: r for r in csv.DictReader(f)}
stocks = [
    dict(
        ts_code=s,
        paper_sector=g,
        local81=s in pool,
        local69=pool.get(s, {}).get("industry_core_member") == "true",
        local_industry=pool.get(s, {}).get("industry", ""),
    )
    for g, (_, codes) in sectors.items()
    for s in codes
]
assert len({r["ts_code"] for r in stocks}) == len(stocks) == 100
print(len(stocks), sum(r["local81"] for r in stocks), sum(r["local69"] for r in stocks))
save("paper_stocks.csv", stocks)
