"""Read-only inventory of top-level author-v3 asset directories.

The output is a small CSV for reviewing storage decisions. Files are never
opened or changed; allocated bytes come from stat blocks (matching ``du`` on
the local filesystem), while apparent bytes sum file lengths.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from pathlib import Path


def inventory(root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.is_symlink():
            continue
        allocated = apparent = count = 0
        suffixes: Counter[str] = Counter()
        for directory, _, filenames in os.walk(child, followlinks=False):
            for name in filenames:
                path = Path(directory) / name
                if path.is_symlink():
                    continue
                stat = path.stat()
                allocated += stat.st_blocks * 512
                apparent += stat.st_size
                count += 1
                suffixes[path.suffix or "<none>"] += 1
        rows.append({
            "directory": str(child),
            "allocated_bytes": allocated,
            "apparent_bytes": apparent,
            "allocated_gib": round(allocated / 1024**3, 4),
            "file_count": count,
            "suffix_counts": ";".join(f"{key}:{value}" for key, value in sorted(suffixes.items())),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/research_v3_author"))
    parser.add_argument("--output", type=Path,
                        default=Path("docs/thesis/实验资产体积盘点_2026-10-01.csv"))
    args = parser.parse_args()
    rows = inventory(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} directories, {sum(int(row['allocated_bytes']) for row in rows)} allocated bytes")


if __name__ == "__main__":
    main()
