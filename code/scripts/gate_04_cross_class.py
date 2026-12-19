#!/usr/bin/env python3
"""False-match check using only the Kaggle dataset: every fractured x non-fractured pair of distinct files.

A match between classes is a false match or a label conflict, so the counts are upper bounds on false matches.
Reads rebuild_v2/; writes gate/cross_class_matches.csv.
"""

from __future__ import annotations

import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from matching.decoding import decode_image_with_diagnostics
from matching.dhash import compute_d4_pose_hashes, pairwise_full_8x8_distance
from matching.ncc64 import max_pose_ncc, pose_vectors
from rebuild_01_search_pairs import WORKERS


def describe(path: str) -> tuple[np.ndarray, np.ndarray]:
    lum = decode_image_with_diagnostics(path)[1]
    return compute_d4_pose_hashes(lum), pose_vectors(lum)


def main() -> None:
    nodes = pd.read_csv(ROOT / "rebuild_v2/nodes.csv")
    with get_context("spawn").Pool(4) as pool:
        desc = pool.map(describe, nodes.full_path, chunksize=16)
    dh, poses = np.stack([d[0] for d in desc]), np.stack([d[1] for d in desc])
    a, b = np.flatnonzero(nodes.label == 1), np.flatnonzero(nodes.label == 0)
    dist = np.concatenate([pairwise_full_8x8_distance(dh[a[i:i + 100]], dh[b]) for i in range(0, len(a), 100)])
    rho = np.maximum(max_pose_ncc(poses[a], poses[b]), max_pose_ncc(poses[b], poses[a]).T)
    c = pd.read_csv(ROOT / "rebuild_v2/candidate_pairs.csv", low_memory=False)
    ok = c[(c.class_a != c.class_b) & c.evidence_tier.isin(["VERIFIED_CANDIDATE", "CONFIRMED_IDENTITY"])]
    ia, ib = {m: k for k, m in enumerate(nodes.md5[a])}, {m: k for k, m in enumerate(nodes.md5[b])}
    sift = np.zeros(dist.shape, bool)
    for x, y in zip(ok.md5_a, ok.md5_b):
        x, y = (x, y) if x in ia else (y, x)
        sift[ia[x], ib[y]] = True
    det = {"dHash<=5": dist <= 5, "dHash<=0": dist == 0, **{f"NCC64>={t}": rho >= t for t in (0.90, 0.95, 0.98, 0.99, 0.995)},
           "SIFT+registration": sift, "NCC64>=0.98 or SIFT": sift | (rho >= 0.98)}
    tab = pd.DataFrame([{"detector": k, "matches": int(m.sum()), "per_million_pairs": round(1e6 * m.mean(), 2),
                         "files_involved": int(m.any(1).sum() + m.any(0).sum())} for k, m in det.items()])
    tab.to_csv(ROOT / "gate/cross_class_matches.csv", index=False)
    print(f"{len(a)} fractured x {len(b)} non-fractured distinct files = {dist.size} pairs; max NCC {rho.max():.4f}\n{tab.to_string(index=False)}")


if __name__ == "__main__":
    main()
