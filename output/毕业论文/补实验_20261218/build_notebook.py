"""Use the tested project notebook's setup and the pinned linkage_v2 archive."""

import csv
import json
import hashlib
import zipfile
from pathlib import Path

out = Path(__file__).resolve().parent
src = json.loads(Path("artifacts/colab_bundle/linkage_v2/run_linkage_v2.ipynb").read_text())


def source(i):
    return "".join(src["cells"][i]["source"])


archive = Path("artifacts/colab_bundle/linkage_v2/linkage_v2.zip")
assert hashlib.sha256(archive.read_bytes()).hexdigest() in source(1)
with zipfile.ZipFile(archive) as z:
    for p in z.namelist():
        if p.endswith(".py"):
            assert z.read(p) == Path(p).read_bytes(), p
with zipfile.ZipFile(
    "artifacts/research_v3_author/thesis_supplement_20261218/v1.zip"
) as z:
    results = {
        r["horizon"]: r
        for r in csv.DictReader(z.read("reports/summary.csv").decode().splitlines())
        if r["arm"] == "MR"
    }
pins = {}
for r in csv.DictReader((out / "paired_inventory.csv").open()):
    if r["arm"] == "MR":
        h, w = r["h"], r["w"]
        pins[f"{h}-MR-{w}"] = dict(
            sha256=r["sha256"], qlike=float(results[h][f"w{w}_qlike"])
        )
assert len(pins) == 10
# This generated notebook embeds verification data. Keep it with the local bundle.
nb = src.copy()
nb["cells"] = []


def add(s, kind="code"):
    cell = dict(
        cell_type=kind,
        id=f"b2-{len(nb['cells'])}",
        metadata={},
        source=s.splitlines(True),
    )
    if kind == "code":
        cell.update(outputs=[], execution_count=None)
        compile(s, "notebook", "exec")
    nb["cells"].append(cell)


add(
    """# 第六章 · 复核多尺度 GRU 的跨种子稳定性

请先在原版 run_linkage_v2.ipynb 完成 all 模式，随后关闭原会话，选择 GPU 运行本笔记。原始 v1、v2 只读，新增结果保存在 MyDrive/thesis_postdefense/linkage_b2。中断后可重新运行。

默认只新增 MR 的 20 次全池拟合。复用 MB、B、MIK 的 42、43、44 三个种子和 MR 的 42，回答加入行业残差是否稳定改善。开启 INCLUDE_SECTOR 后另加 MCplus 的 300 个行业拟合。排名仅限本次入选模型。""",
    "markdown",
)
add(
    "INCLUDE_SECTOR = False  # @param {type:\"boolean\"}\nMODE = 'all'  # 仅沿用环境检查\n"
    + source(1).split("\n", 1)[1].split("print('输出目录'")[0]
    + """
validation=json.loads((out/'reports/validation.json').read_text())
assert validation['status']=='passed' and validation['new_fits']==160, '先完成原版 all 模式'
print('原版已验收',validation['new_fits'],'新增拟合',320 if INCLUDE_SECTOR else 20)"""
)
add("## 环境检查与小样本测试", "markdown")
add(source(2))
add(
    "## 训练并核对五窗预测\n按股票等权，主检验使用 5 日同步块。每个种子和指标分别对两个期限的全部预定比较作 Holm 校正。",
    "markdown",
)
add(
    "(repo/'mr_pins.json').write_text("
    + repr(json.dumps(pins))
    + ")\n(repo/'b2.py').write_text("
    + repr((out / "b2.py").read_text())
    + ")\nrun('b2.py',base,'sector' if INCLUDE_SECTOR else 'pool')"
)
add("""dest=base/'linkage_b2'/('with_sector' if INCLUDE_SECTOR else 'pool')
print((dest/'validation.json').read_text())
for name in ['ranking','stability']:
    print((dest/(name+'.csv')).read_text())""")
add(
    "先看 stability.csv 的 positive_seeds 和平均降损，再看 ranking.csv 的名次变化。种子只反映重复训练的波动，三个种子共用同一段样本外日期。",
    "markdown",
)
(archive.parent / "B2_colab.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
