"""Write a reproducibility manifest after a completed Rust date-parallel run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--output-root", type=Path, required=True)
parser.add_argument("--source-root", type=Path, required=True)
parser.add_argument("--reference-root", type=Path, required=True)
args = parser.parse_args()

base = sorted(args.output_root.glob("year=*/trade_date=*/base.parquet"))
panel = sorted(args.output_root.glob("year=*/trade_date=*/panel.parquet"))
if not base or len(base) != len(panel):
    raise SystemExit("incomplete Rust output: base/panel partitions differ")
digest = hashlib.sha256()
for path in base + panel:
    stat = path.stat()
    digest.update(f"{path.relative_to(args.output_root)}:{stat.st_size}".encode())
payload = {
    "asset": "rust_full_v1",
    "implementation": "rust/target/release/intraday-vol-rust",
    "date_partitions": len(base),
    "base_files": len(base),
    "panel_files": len(panel),
    "output_fingerprint": digest.hexdigest(),
    "source_root": str(args.source_root),
    "reference_root": str(args.reference_root),
    "universe_status": "unverified_legacy_membership",
    "returns": "adjacent close-to-close only within AM/PM; excludes minute_index 0 and 121",
    "parallelism": 4,
    "numerical_comparison": "Python/Rust rtol=1e-10, atol=1e-14; near-zero rv_5m raw-log reporting values are accepted by underlying-rv tolerance",
}
(args.output_root / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False))
