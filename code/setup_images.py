#!/usr/bin/env python3
"""Connect this package to your own download of the Kaggle images. Run once, before any other script.

Usage: python setup_images.py --images "/path/to/Bone_Fracture_Binary_Classification"
The folder must contain train/, val/ and test/. Every file is compared with the stored MD5 value; nothing is changed or uploaded.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import sys
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parent
TABLES = {"corpus_fingerprints.csv": CODE / "diagnostics/corpus_fingerprints.csv",
          "dataset_unified_zero_leakage_split.csv": CODE.parent / "unified_zero_leakage_split/dataset_unified_zero_leakage_split.csv"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--skip-check", action="store_true", help="write the tables without reading the images (enough for the analysis of saved predictions)")
    a = ap.parse_args()
    root = a.images.expanduser().resolve()
    fp = pd.read_csv(CODE / "inputs/corpus_fingerprints.csv", low_memory=False)
    if not a.skip_check:
        bad = [p for p, m in zip(fp.relative_path, fp.md5) if not (root / p).is_file() or hashlib.md5((root / p).read_bytes()).hexdigest() != m]
        if bad:
            sys.exit(f"{len(bad)} of {len(fp)} files are missing or different, for example: {bad[0]}")
        print(f"all {len(fp)} images match")
    for name, target in TABLES.items():
        t = pd.read_csv(CODE / "inputs" / name, low_memory=False, dtype=str, keep_default_na=False)
        t.insert(t.columns.get_loc("relative_path") + 1, "full_path", [str(root / p) for p in t.relative_path])
        target.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(target, index=False)
    n = pd.read_csv(CODE / "inputs/nodes.csv", dtype=str, keep_default_na=False)
    n.insert(2, "full_path", [str(root / p) for p in n.relative_path])
    n.drop(columns="relative_path").to_csv(CODE / "rebuild_v2/nodes.csv", index=False)
    for z in CODE.rglob("*.csv.gz"):
        with gzip.open(z, "rb") as src, open(z.with_suffix(""), "wb") as dst:
            shutil.copyfileobj(src, dst)
    (CODE / "manuscript").mkdir(exist_ok=True)
    print("ready")


if __name__ == "__main__":
    main()
