"""Package the minimal input bundle required to run postdefense experiments on Google Colab."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


PROJECT = Path(__file__).resolve().parents[1]
BASE = PROJECT / "artifacts/research_v3_author"
ARCHIVES = PROJECT / "artifacts/_archives_20261027"
DEFAULT_OUT = PROJECT / "artifacts/colab_bundle"

SINGLE_FILES = [
    ("reference/trading_calendar.parquet", None),
    ("reference/fixed_universe/members.parquet", None),
    ("industry_core_frozen_v1/classification.csv", None),
    (
        "table4_unseen_2021_expanded_60m/members.parquet",
        "research_v3_author__table4_unseen_2021_expanded_60m.tar.zst",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_zstd() -> str:
    for candidate in (shutil.which("zstd"), "/opt/homebrew/bin/zstd", "/usr/local/bin/zstd"):
        if candidate and Path(candidate).is_file():
            return candidate
    raise FileNotFoundError("zstd executable not found; install zstd or put it on PATH")


def extract_from_archive(archive_name: str, members: list[str], dest_root: Path) -> None:
    archive_path = ARCHIVES / archive_name
    if not archive_path.is_file():
        raise FileNotFoundError(f"missing archive: {archive_path}")
    zstd = find_zstd()
    proc = subprocess.Popen([zstd, "-dc", str(archive_path)], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    cmd = ["tar", "-xf", "-", "-C", str(dest_root), *members]
    tar_res = subprocess.run(cmd, stdin=proc.stdout, capture_output=True, text=True)
    proc.stdout.close()
    zstd_rc = proc.wait()
    if zstd_rc != 0 or tar_res.returncode != 0:
        raise RuntimeError(
            f"failed extracting {members} from {archive_name}: "
            f"zstd={zstd_rc}, tar={tar_res.returncode}, stderr={tar_res.stderr}"
        )


def archive_members(archive_name: str, prefix: str) -> list[str]:
    archive_path = ARCHIVES / archive_name
    zstd = find_zstd()
    proc = subprocess.Popen([zstd, "-dc", str(archive_path)], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    res = subprocess.run(["tar", "-tf", "-"], stdin=proc.stdout, capture_output=True, text=True, check=True)
    proc.stdout.close()
    proc.wait()
    return [line for line in res.stdout.splitlines() if line.startswith(prefix) and not line.endswith("/")]


def build_bundle(output_dir: Path = DEFAULT_OUT) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tar_path = output_dir / "colab_inputs_minimal.tar.gz"
    manifest_path = output_dir / "colab_inputs_minimal.manifest.json"
    entries: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="colab-bundle-") as tmp_str:
        staging = Path(tmp_str)

        # 1. Single required metadata/member files.
        for rel, archive in SINGLE_FILES:
            online = BASE / rel
            if online.is_file():
                src = online
            else:
                if archive is None:
                    raise FileNotFoundError(f"required file missing online with no archive fallback: {online}")
                extract_from_archive(archive, [f"research_v3_author/{rel}"], staging)
                src = staging / "research_v3_author" / rel
            dst = staging / "bundle" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        # 2. 30m and 60m observations_fixed81_zero_flags (online if present, else from archive).
        obs_archive = "research_v3_author__observations_fixed81_zero_flags.tar.zst"
        for h in (30, 60):
            rel_dir = f"observations_fixed81_zero_flags/horizon={h}"
            online_dir = BASE / rel_dir
            online_parquets = sorted(online_dir.rglob("*.parquet")) if online_dir.is_dir() else []
            if len(online_parquets) >= 82:
                for p in online_parquets:
                    rel = p.relative_to(BASE)
                    dst = staging / "bundle" / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dst)
            else:
                members = archive_members(obs_archive, f"research_v3_author/{rel_dir}/")
                if not members:
                    raise FileNotFoundError(f"no members found for {rel_dir} in {obs_archive}")
                extract_from_archive(obs_archive, members, staging)
                for m in members:
                    rel = Path(m).relative_to("research_v3_author")
                    src = staging / m
                    if src.is_file():
                        dst = staging / "bundle" / rel
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, dst)

        bundle_root = staging / "bundle"
        files = sorted(p for p in bundle_root.rglob("*") if p.is_file())
        with tarfile.open(tar_path, "w:gz") as tf:
            for f in files:
                rel = f.relative_to(bundle_root)
                tf.add(f, arcname=str(rel))
                entries.append(
                    {
                        "path": str(rel),
                        "bytes": f.stat().st_size,
                        "sha256": sha256_file(f),
                    }
                )

    manifest = {
        "bundle": tar_path.name,
        "bundle_bytes": tar_path.stat().st_size,
        "bundle_sha256": sha256_file(tar_path),
        "extract_target": "artifacts/research_v3_author/",
        "file_count": len(entries),
        "total_uncompressed_bytes": sum(e["bytes"] for e in entries),
        "files": entries,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return tar_path, manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    tar_path, manifest_path = build_bundle(args.output_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "bundle": str(tar_path),
                "manifest": str(manifest_path),
                "file_count": manifest["file_count"],
                "bundle_mib": round(manifest["bundle_bytes"] / 2**20, 2),
                "uncompressed_mib": round(manifest["total_uncompressed_bytes"] / 2**20, 2),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
