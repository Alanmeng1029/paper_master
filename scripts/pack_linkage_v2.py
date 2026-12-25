"""Build an isolated supplement from checked v1 inputs and the current source files."""

import json
import re
import hashlib
import zipfile
from intraday_volatility.linkage_v2 import (
    CODE,
    MANIFEST,
    PROJECT,
    BASE,
    CFG,
    digest,
    read,
    plan,
)

# Baselines live only in the private runtime bundle, outside the published sources.
pins = PROJECT / "configs/linkage_v2_baselines.json"
if not pins.is_file():
    raise FileNotFoundError(
        f"Local input required: {pins}. Supply a verified v1 baseline mapping "
        "keyed by horizon-arm-window with sha256 and qlike for each seed-42 forecast."
    )
bundle = PROJECT / "artifacts/colab_bundle"
out = bundle / "linkage_v2"
out.mkdir(parents=True, exist_ok=True)
source = bundle / "linkage_v1/linkage_v1.zip"
archive = out / "linkage_v2.zip"
manifest = read(bundle / "colab_inputs_minimal.manifest.json")
if manifest["bundle_sha256"] != CFG["input_sha256"]:
    raise ValueError("wrong manifest")
with (
    zipfile.ZipFile(source) as original,
    zipfile.ZipFile(
        archive.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED, compresslevel=2
    ) as new,
):
    for path in [
        *CODE,
        PROJECT / "tests/test_linkage.py",
        PROJECT / "tests/test_linkage_v2.py",
    ]:
        new.write(
            path if path != MANIFEST else bundle / "colab_inputs_minimal.manifest.json",
            path.relative_to(PROJECT),
        )
    for f in manifest["files"]:
        path = str(BASE.relative_to(PROJECT) / f["path"])
        data = original.read(path)
        if hashlib.sha256(data).hexdigest() != f["sha256"]:
            raise ValueError(path)
        new.writestr(
            zipfile.ZipInfo(path),
            data,
            compress_type=zipfile.ZIP_DEFLATED,
            compresslevel=2,
        )
archive.with_suffix(".tmp").replace(archive)
with zipfile.ZipFile(archive) as z:
    if z.testzip() or len(z.namelist()) != len(set(z.namelist())):
        raise ValueError("bad archive")
nb = PROJECT / "colab/run_linkage_v2.ipynb"
notebook = read(nb)
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        cell["source"] = [
            re.sub(r"^expected = '(?:[0-9a-f]{64}|LOCAL_ARCHIVE)'", f"expected = '{digest(archive)}'", s)
            if s.startswith("expected = ")
            else s
            for s in cell["source"]
        ]
        compile("".join(cell["source"]), cell["id"], "exec")
if digest(archive) not in json.dumps(notebook):
    raise ValueError("Missing notebook archive checksum")
rendered = json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
target = out / nb.name
target.write_text(rendered)
(out / "SHA256SUMS").write_text(
    "".join(f"{digest(f)}  {f.name}\n" for f in (archive, target))
)
print(len(plan()), out, (out / "SHA256SUMS").read_text())
