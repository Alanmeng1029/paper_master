"""Build a self-contained Colab input zip without Git, unrelated assets or prior outputs."""

import json, shutil, tarfile, hashlib, zipfile, re
from pathlib import Path
from intraday_volatility.linkage_run import (
    SOURCES,
    CFG,
    PROJECT,
    BASE,
    digest,
    MANIFEST,
)

bundle = PROJECT / "artifacts/colab_bundle"
out = bundle / "linkage_v1"
out.mkdir(parents=True, exist_ok=True)
archive = bundle / "colab_inputs_minimal.tar.gz"
manifest = bundle / "colab_inputs_minimal.manifest.json"
assert (
    digest(archive)
    == CFG["input_sha256"]
    == json.loads(manifest.read_text())["bundle_sha256"]
)
target = out / "linkage_v1.zip"
with zipfile.ZipFile(
    target.with_suffix(".tmp"), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
) as z:
    for path in SOURCES:
        z.write(path, path.relative_to(PROJECT))
    z.write(manifest, MANIFEST.relative_to(PROJECT))
    entries = {
        f["path"]: f["sha256"] for f in json.loads(manifest.read_text())["files"]
    }
    with tarfile.open(archive) as tf:
        for f in tf:
            if (
                not f.isfile()
                or f.name not in entries
                or ".." in Path(f.name).parts
                or Path(f.name).is_absolute()
            ):
                raise ValueError(f.name)
            raw = tf.extractfile(f).read()
            if hashlib.sha256(raw).hexdigest() != entries.pop(f.name):
                raise ValueError(f.name)
            info = zipfile.ZipInfo(str(BASE.relative_to(PROJECT) / f.name))
            z.writestr(info, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=2)
    if entries:
        raise ValueError("missing inputs")
    rel = "tests/test_linkage.py"
    z.write(PROJECT / rel, rel)
target.with_suffix(".tmp").replace(target)
shutil.copyfile(PROJECT / "colab/run_linkage.ipynb", out / "run_linkage.ipynb")
(out / "SHA256SUMS").write_text(
    "".join(
        f"{digest(f)}  {f.name}\n"
        for f in sorted(out.iterdir())
        if f.suffix in {".zip", ".ipynb", ".md"}
    )
)
print(out, target.stat().st_size, digest(target))
