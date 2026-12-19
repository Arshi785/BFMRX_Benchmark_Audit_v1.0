#!/usr/bin/env python3
"""Search every pair of distinct files for copies and verify the candidates.

1. NCC64 over all pairs (best D4 pose).
2. SIFT + affine RANSAC screen over all pairs, mirrored and not.
3. Full registration check (`verify_image_pair`) on every candidate:
   NCC64 >= 0.95, screen inliers >= 12, or same class and filename stem.
Output: rebuild_v2/candidate_pairs.csv (one row per candidate, unique-MD5 files only).
"""

from __future__ import annotations

import sys
import time
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from matching.decoding import decode_image_with_diagnostics
from matching.geometric import verify_image_pair
from matching.ncc64 import max_pose_ncc, pose_vectors

OUT = ROOT / "rebuild_v2"
SCREEN_INLIERS, NCC_CANDIDATE, WORKERS = 12, 0.95, 10
KEEP = ["evidence_tier", "n_inliers", "ransac_inlier_ratio", "inlier_grid_cells_4x4", "inlier_hull_area_frac",
        "overlap_min_frac", "reg_ncc", "reg_ssim", "reg_grad_ncc", "reflected", "rotation_deg", "scale_norm_to_dims"]


def load_unique() -> pd.DataFrame:
    fp = pd.read_csv(ROOT / "diagnostics" / "corpus_fingerprints.csv", low_memory=False)
    return fp.drop_duplicates("md5").reset_index(drop=True)


def sift_features(lum: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    scale = 384 / max(lum.shape)
    small = cv2.resize(lum, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    kps, des = cv2.SIFT_create(600, contrastThreshold=0.02).detectAndCompute(small, None)
    if des is None or len(kps) < 8:
        return None
    return np.float32([k.pt for k in kps]), des


def describe(path: str) -> tuple:
    cv2.setNumThreads(1)
    _, lum = decode_image_with_diagnostics(path)
    return pose_vectors(lum), sift_features(lum), sift_features(np.ascontiguousarray(np.fliplr(lum)))


def screen_inliers(a: tuple | None, b: tuple | None, matcher: cv2.BFMatcher) -> int:
    if a is None or b is None:
        return 0
    good = [p[0] for p in matcher.knnMatch(a[1], b[1], k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < SCREEN_INLIERS:
        return 0
    model, mask = cv2.estimateAffine2D(a[0][[m.queryIdx for m in good]], b[0][[m.trainIdx for m in good]],
                                       ransacReprojThreshold=5)
    return 0 if model is None else int(mask.sum())


def init_screen(plain: list, mirrored: list) -> None:
    cv2.setNumThreads(1)
    globals().update(PLAIN=plain, MIRRORED=mirrored, BF=cv2.BFMatcher())


def screen_row(i: int) -> list[tuple[int, int, int]]:
    cv2.setRNGSeed(i)
    out = []
    for j in range(i + 1, len(PLAIN)):
        n = max(screen_inliers(PLAIN[i], PLAIN[j], BF), screen_inliers(MIRRORED[i], PLAIN[j], BF))
        if n >= SCREEN_INLIERS:
            out.append((i, j, n))
    return out


def verify(task: tuple[int, int, str, str]) -> dict:
    cv2.setNumThreads(1)
    i, j, pa, pb = task
    res, _ = verify_image_pair(pa, pb)
    return {"i": i, "j": j, **{k: getattr(res, k) for k in KEEP}}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    uniq, t0 = load_unique(), time.time()
    n, ctx = len(uniq), get_context("spawn")
    with ctx.Pool(WORKERS) as pool:
        desc = pool.map(describe, uniq.full_path, chunksize=16)
    print(f"described {n} files, {time.time() - t0:.0f}s", flush=True)
    poses = np.stack([d[0] for d in desc])
    rho = np.maximum(max_pose_ncc(poses, poses), 0)
    rho = np.maximum(rho, rho.T).astype(np.float32)
    np.save(OUT / "ncc64_unique.npy", rho)

    with ctx.Pool(WORKERS, init_screen, ([d[1] for d in desc], [d[2] for d in desc])) as pool:
        hits = [h for rows in pool.imap_unordered(screen_row, range(n), chunksize=8) for h in rows]
    screen = {(i, j): s for i, j, s in hits}
    print(f"screen hits {len(screen)}, {time.time() - t0:.0f}s", flush=True)

    cand = set(screen) | {(int(i), int(j)) for i, j in np.argwhere(np.triu(rho, 1) >= NCC_CANDIDATE)}
    for _, g in uniq.groupby(["class", "stem_v2"]):
        idx = g.index.tolist()
        cand |= {(a, b) for x, a in enumerate(idx) for b in idx[x + 1:]}
    tasks = [(i, j, uniq.full_path[i], uniq.full_path[j]) for i, j in sorted(cand)]
    print(f"candidates {len(tasks)}", flush=True)
    with ctx.Pool(WORKERS) as pool:
        rows = list(pool.imap_unordered(verify, tasks, chunksize=32))
    out = pd.DataFrame(rows).sort_values(["i", "j"])
    out["ncc64"] = rho[out.i, out.j]
    out["screen_inliers"] = [screen.get((i, j), 0) for i, j in zip(out.i, out.j)]
    for side, col in (("a", "i"), ("b", "j")):
        for f in ("image_id", "md5", "class", "filename", "stem_v2"):
            out[f"{f}_{side}"] = uniq.loc[out[col], f].to_numpy()
    out.to_csv(OUT / "candidate_pairs.csv", index=False)
    print(f"done {len(out)} pairs, {time.time() - t0:.0f}s\n{out.evidence_tier.value_counts()}", flush=True)


if __name__ == "__main__":
    main()
