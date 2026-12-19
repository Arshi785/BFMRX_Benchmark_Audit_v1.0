#!/usr/bin/env python3
"""Detector gate, part 1: re-run the 240 known-copy pairs on the current code.

Reports recall per transformation, an NCC threshold sweep, confidence intervals
clustered on the 30 source radiographs, and the gate behind every miss.
The 240 old negatives are NOT used for false-positive rates: they were selected
with dHash >= 6 and correlation <= 0.87, so those detectors could not fail on them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from matching.decoding import decode_image_with_diagnostics
from matching.dhash import compute_d4_pose_hashes, pairwise_full_8x8_distance
from matching.geometric import GeometricResult, verify_image_pair
from matching.ncc64 import max_pose_ncc, pose_vectors

TAUS = (0.90, 0.95, 0.98, 0.99, 0.995)


def failed_gates(r: GeometricResult) -> str:
    """Names of the strong-match conditions that the pair does not meet."""
    checks = {
        "inliers>=12": r.n_inliers >= 12, "inlier_ratio>=0.45": r.ransac_inlier_ratio >= 0.45,
        "grid>=4": r.inlier_grid_cells_4x4 >= 4, "hull>=0.05": r.inlier_hull_area_frac >= 0.05,
        "interior>=0.70": r.inlier_interior_frac >= 0.70, "scale": 0.25 <= r.scale_norm_to_dims <= 4.0,
        "overlap>=0.30": r.overlap_min_frac >= 0.30, "rmse<=0.025": r.reproj_rmse_norm <= 0.025,
        "reg_ncc>=0.85": r.reg_ncc >= 0.85, "reg_ssim>=0.65": r.reg_ssim >= 0.65, "reg_grad>=0.55": r.reg_grad_ncc >= 0.55,
    }
    return "; ".join(k for k, ok in checks.items() if not ok)


def cluster_ci(hit: np.ndarray, source: np.ndarray, n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval that resamples source radiographs, not pairs."""
    means = pd.Series(hit.astype(float)).groupby(source).mean().to_numpy()
    draws = np.random.default_rng(seed).integers(0, len(means), (n_boot, len(means)))
    lo, hi = np.percentile(means[draws].mean(1), [2.5, 97.5])
    return round(100 * lo, 1), round(100 * hi, 1)


def main() -> None:
    old = pd.read_csv(ROOT / "diagnostics/controlled_benchmark/controlled_benchmark_results.csv")
    rows = []
    for r in old.itertuples():
        _, a = decode_image_with_diagnostics(r.path_a)
        _, b = decode_image_with_diagnostics(r.path_b)
        res, _ = verify_image_pair(r.path_a, r.path_b)
        pa, pb = pose_vectors(a)[None], pose_vectors(b)[None]
        d8 = int(pairwise_full_8x8_distance(compute_d4_pose_hashes(a), compute_d4_pose_hashes(b)))
        rows.append({"pair_tag": r.pair_tag, "truth": r.truth, "category": r.category, "source_id": r.image_a_id,
                     "ncc64": max(max_pose_ncc(pa, pb)[0, 0], max_pose_ncc(pb, pa)[0, 0]), "dhash": d8,
                     "sift": int(res.evidence_tier in ("CONFIRMED_IDENTITY", "VERIFIED_CANDIDATE")),
                     "sift_before": r.pred_Full_SIFT_Reg_SSIM_NCC, "n_inliers": res.n_inliers,
                     "reg_ncc": res.reg_ncc, "reg_ssim": res.reg_ssim, "failed_gates": failed_gates(res)})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "gate/controlled_pairs.csv", index=False)
    print("SIFT decisions that differ from the earlier run:", int((df.sift != df.sift_before).sum()))
    pos = df[df.truth == 1]
    det = {"dHash<=5": pos.dhash <= 5, **{f"NCC64>={t}": pos.ncc64 >= t for t in TAUS}, "SIFT+registration": pos.sift == 1,
           "NCC64>=0.98 or SIFT": (pos.ncc64 >= 0.98) | (pos.sift == 1)}
    out = []
    for name, hit in det.items():
        lo, hi = cluster_ci(hit.to_numpy(), pos.source_id.to_numpy())
        out.append({"detector": name, "recall": round(100 * hit.mean(), 1), "ci_low": lo, "ci_high": hi,
                    "sources_fully_found": int(hit.groupby(pos.source_id).all().sum()),
                    **(100 * hit.groupby(pos.category).mean()).round(0).astype(int).to_dict()})
    tab = pd.DataFrame(out)
    tab.to_csv(ROOT / "gate/controlled_recall.csv", index=False)
    print(tab.to_string(index=False))
    print(pos[pos.sift == 0][["pair_tag", "n_inliers", "reg_ncc", "reg_ssim", "ncc64", "failed_gates"]].to_string(index=False))


if __name__ == "__main__":
    main()
