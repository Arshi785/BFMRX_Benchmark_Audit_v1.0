#!/usr/bin/env python3
"""
BFMRX_Leakage_Revision_v2/scripts/run_controlled_identity_benchmark.py
================================================================================
Controlled Radiograph-Identity Benchmark on ORIGINAL Unaugmented BFMRX Scans.

Evaluates 7 methods head-to-head on mathematically known ground-truth positives
(30 distinct unaugmented rectangular BFMRX originals x 8 controlled transforms
= 240 known-identity pairs) vs. 240 distinct-scan BFMRX negatives (80 hard
same-class high-correlation pairs, 80 hard opposite-class pairs, 80 random
distinct controls):
  1. dHash_full_8x8_le_5
  2. dHash_full_8x8_le_0
  3. D4_WholeFrame_NCC_SSIM        (NCC >= 0.85 & SSIM >= 0.70, no RANSAC)
  4. ORB_RANSAC_GeomOnly           (ORB + Similarity RANSAC + spatial checks)
  5. SIFT_RANSAC_GeomOnly          (SIFT + Similarity RANSAC + spatial checks)
  6. D4_ECC_DirectReg              (Top-2 D4 init + Euclidean ECC reg + SSIM/NCC)
  7. Full_Pipeline_SIFT_Reg_SSIM_NCC (L1 + L2 SIFT-RANSAC + L3 Reg SSIM/NCC/gNCC)

Does NOT modify manual_validation/, splits, checkpoints, or manuscript files.
================================================================================
"""

from __future__ import annotations

import hashlib
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity as skimage_ssim

V2_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V2_ROOT))

from matching.correlation import aspect_ratio_min_diff, batch_max_d4_corr, compute_thumbnail32
from matching.decoding import decode_image_with_diagnostics, luminance_bt601_floor
from matching.dhash import compute_d4_pose_hashes, pairwise_full_8x8_distance
from matching.geometric import (
    _safe_pearson_ncc,
    compute_d4_whole_image_similarity,
    verify_image_pair,
)


def _apply_controlled_transforms(lum: np.ndarray, idx: int, out_dir: Path, base_tag: str) -> List[Tuple[str, Path]]:
    """Generate 8 known-identity transformed files on disk from native luminance `lum`."""
    h, w = lum.shape
    out: List[Tuple[str, Path]] = []

    # T1: Aspect-preserving downsample (0.5x or short edge 224)
    s1 = min(0.5, 224.0 / float(min(w, h))) if min(w, h) > 300 else 0.55
    t1 = cv2.resize(lum, (max(64, int(round(w * s1))), max(64, int(round(h * s1)))), interpolation=cv2.INTER_AREA)
    p1 = out_dir / f"{base_tag}_T1_resize_down.png"
    Image.fromarray(t1).save(p1, format="PNG")
    out.append(("T1_resize_down", p1))

    # T2: Kaggle-style anisotropic squash to 224x224 JPEG
    t2 = cv2.resize(lum, (224, 224), interpolation=cv2.INTER_AREA)
    p2 = out_dir / f"{base_tag}_T2_aspect_squash_224.jpg"
    Image.fromarray(t2).convert("RGB").save(p2, format="JPEG", quality=92)
    out.append(("T2_aspect_squash_224", p2))

    # T3: Heavy JPEG recompression (q=40)
    p3 = out_dir / f"{base_tag}_T3_jpeg_q40.jpg"
    Image.fromarray(lum).convert("RGB").save(p3, format="JPEG", quality=40)
    out.append(("T3_jpeg_q40", p3))

    # T4: Arbitrary non-90 rotation (+17 or -23 deg alternating)
    angle = 17.0 if (idx % 2 == 0) else -23.0
    M4 = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
    t4 = cv2.warpAffine(lum, M4, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    p4 = out_dir / f"{base_tag}_T4_rotate_arbitrary.png"
    Image.fromarray(t4).save(p4, format="PNG")
    out.append(("T4_rotate_arbitrary", p4))

    # T5: Dihedral horizontal mirror + 90 deg CCW rotation
    t5 = np.rot90(np.fliplr(lum), 1)
    p5 = out_dir / f"{base_tag}_T5_mirror_rot90.jpg"
    Image.fromarray(t5).convert("RGB").save(p5, format="JPEG", quality=90)
    out.append(("T5_mirror_rot90", p5))

    # T6: Off-center subcrop (80% x 80% = 64% area)
    cw, ch = int(round(w * 0.80)), int(round(h * 0.80))
    x0 = (w - cw) // 3
    y0 = (h - ch) // 2
    t6 = lum[y0 : y0 + ch, x0 : x0 + cw]
    p6 = out_dir / f"{base_tag}_T6_crop_64pct.png"
    Image.fromarray(t6).save(p6, format="PNG")
    out.append(("T6_crop_64pct", p6))

    # T7: Nonlinear gamma + linear contrast/brightness windowing
    norm_f = lum.astype(np.float32) / 255.0
    t7 = np.clip((norm_f ** 1.35) * 210.0 + 18.0, 0, 255).astype(np.uint8)
    p7 = out_dir / f"{base_tag}_T7_contrast_gamma.png"
    Image.fromarray(t7).save(p7, format="PNG")
    out.append(("T7_contrast_gamma", p7))

    # T8: Combined stress test (224x224 squash + 15deg rot + optional mirror + gamma=1.2 + JPEG q55)
    sq = cv2.resize(lum, (224, 224), interpolation=cv2.INTER_AREA)
    if idx % 2 == 1:
        sq = np.fliplr(sq)
    M8 = cv2.getRotationMatrix2D((112.0, 112.0), 15.0, 1.0)
    sq_r = cv2.warpAffine(sq, M8, (224, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    t8 = np.clip(((sq_r.astype(np.float32) / 255.0) ** 1.20) * 220.0 + 12.0, 0, 255).astype(np.uint8)
    p8 = out_dir / f"{base_tag}_T8_combined_stress.jpg"
    Image.fromarray(t8).convert("RGB").save(p8, format="JPEG", quality=55)
    out.append(("T8_combined_stress", p8))

    return out


def _orb_ransac_geom_only(lum_a: np.ndarray, lum_b: np.ndarray) -> bool:
    """Baseline ORB + Similarity RANSAC + identical Level 2 spatial gates (without Level 3 SSIM/NCC)."""
    orb = cv2.ORB_create(nfeatures=2500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    ha, wa = lum_a.shape
    hb, wb = lum_b.shape
    erode_k = np.ones((5, 5), np.uint8)
    fg_a = cv2.erode((lum_a > 5).astype(np.uint8), erode_k)
    fg_b = cv2.erode((lum_b > 5).astype(np.uint8), erode_k)

    modes = [(None, "nat")]
    if aspect_ratio_min_diff(wa, ha, wb, hb) > 0.03:
        modes.append((336, "sq"))

    for norm_sz, _ in modes:
        wa_w = cv2.resize(lum_a, (norm_sz, norm_sz)) if norm_sz else lum_a
        wb_w = cv2.resize(lum_b, (norm_sz, norm_sz)) if norm_sz else lum_b
        sxa = (norm_sz / float(wa)) if norm_sz else 1.0
        sya = (norm_sz / float(ha)) if norm_sz else 1.0
        sxb = (norm_sz / float(wb)) if norm_sz else 1.0
        syb = (norm_sz / float(hb)) if norm_sz else 1.0
        kp_b, des_b = orb.detectAndCompute(wb_w, None)
        if des_b is None or len(kp_b) < 8:
            continue
        pts_b = np.asarray([k.pt for k in kp_b], dtype=np.float32)
        hw_b, ww_b = wb_w.shape
        th = max(3.0, 0.025 * float(min(ww_b, hw_b)))

        for reflected in (False, True):
            src_w = np.fliplr(wa_w) if reflected else wa_w
            src_fg = np.fliplr(fg_a) if reflected else fg_a
            kp_a, des_a = orb.detectAndCompute(src_w, None)
            if des_a is None or len(kp_a) < 8:
                continue
            pts_a = np.asarray([k.pt for k in kp_a], dtype=np.float32)
            knn = bf.knnMatch(des_a, des_b, k=2)
            matches = [(p[0].queryIdx, p[0].trainIdx) for p in knn if len(p) == 2 and p[0].distance < 0.80 * p[1].distance]
            if len(matches) < 12:
                continue
            sp_w = np.asarray([pts_a[i] for i, _ in matches], dtype=np.float32)
            dp_w = np.asarray([pts_b[j] for _, j in matches], dtype=np.float32)
            M_w, inl_m = cv2.estimateAffinePartial2D(sp_w, dp_w, method=cv2.RANSAC, ransacReprojThreshold=th, maxIters=5000, confidence=0.999)
            if M_w is None or inl_m is None:
                continue
            inl = inl_m.ravel().astype(bool)
            n_inl = int(inl.sum())
            if n_inl < 12 or (n_inl / len(matches)) < 0.45:
                continue

            S_a = np.array([[sxa, 0.0, 0.0], [0.0, sya, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            S_b_inv = np.array([[1.0 / sxb, 0.0, 0.0], [0.0, 1.0 / syb, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            M_orig = np.einsum("ij,jk,kl->il", S_b_inv, np.vstack([M_w.astype(np.float64), [0.0, 0.0, 1.0]]), S_a)[:2, :]

            sx = math.hypot(M_orig[0, 0], M_orig[1, 0])
            sy = math.hypot(M_orig[0, 1], M_orig[1, 1])
            scale_norm = math.sqrt(max(sx * sy, 1e-12)) * math.sqrt(float(wa * ha) / float(wb * hb))
            if not (0.25 <= scale_norm <= 4.0):
                continue

            sp_o = np.column_stack([sp_w[inl, 0] / sxa, sp_w[inl, 1] / sya]).astype(np.float64)
            dp_o = np.column_stack([dp_w[inl, 0] / sxb, dp_w[inl, 1] / syb]).astype(np.float64)
            pred = np.einsum("ij,kj->ik", sp_o, M_orig[:, :2]) + M_orig[:, 2]
            rmse_norm = float(np.sqrt(np.mean(np.sum((pred - dp_o) ** 2, axis=1)))) / float(min(wb, hb))
            if rmse_norm > 0.025:
                continue

            xs, ys = dp_o[:, 0], dp_o[:, 1]
            hull_frac = float(cv2.contourArea(cv2.convexHull(dp_o.astype(np.float32)))) / float(wb * hb)
            grid4 = len(set(zip(np.clip((xs / wb * 4).astype(int), 0, 3).tolist(), np.clip((ys / hb * 4).astype(int), 0, 3).tolist())))
            interior_frac = float(np.mean(
                (src_fg[np.clip(np.round(sp_o[:, 1]).astype(int), 0, ha - 1), np.clip(np.round(sp_o[:, 0]).astype(int), 0, wa - 1)] > 0)
                & (fg_b[np.clip(np.round(dp_o[:, 1]).astype(int), 0, hb - 1), np.clip(np.round(dp_o[:, 0]).astype(int), 0, wb - 1)] > 0)
            ))
            mask_w = cv2.warpAffine(np.full((ha, wa), 255, dtype=np.uint8), M_orig, (wb, hb), flags=cv2.INTER_NEAREST) > 0
            det_sq = max(abs(float(M_orig[0, 0] * M_orig[1, 1] - M_orig[0, 1] * M_orig[1, 0])), 1e-9)
            ov_min = min(float(mask_w.sum()) / max(float(wa * ha) * det_sq, 1.0), float(mask_w.sum()) / float(wb * hb))
            if grid4 >= 4 and hull_frac >= 0.05 and interior_frac >= 0.70 and ov_min >= 0.30:
                return True
    return False


def _d4_ecc_direct_reg(lum_a: np.ndarray, lum_b: np.ndarray) -> Tuple[bool, float, float, float]:
    """
    Pure intensity-based registration baseline (top-2 D4 pose init -> cv2.findTransformECC
    Euclidean refinement on common (224, 224) canvas), evaluating aligned NCC and SSIM.
    """
    W_sz = 224
    wb_norm = cv2.resize(lum_b, (W_sz, W_sz), interpolation=cv2.INTER_AREA)
    wb_f = wb_norm.astype(np.float32)

    poses_norm = []
    for base in (lum_a, np.fliplr(lum_a)):
        for k in range(4):
            p = np.rot90(base, k) if k > 0 else base
            pr = cv2.resize(p, (W_sz, W_sz), interpolation=cv2.INTER_AREA)
            ncc0 = _safe_pearson_ncc(pr, wb_norm)
            poses_norm.append((ncc0, pr))
    poses_norm.sort(key=lambda x: -x[0])

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
    best_ncc = -1.0
    best_ssim = 0.0
    best_ov = 0.0
    converged_any = False

    for _, pa_norm in poses_norm[:2]:
        warp_mat = np.eye(2, 3, dtype=np.float32)
        try:
            _, warp_mat = cv2.findTransformECC(
                wb_f, pa_norm.astype(np.float32), warp_mat,
                cv2.MOTION_EUCLIDEAN, criteria, None, 3
            )
            converged_any = True
        except cv2.error:
            warp_mat = np.eye(2, 3, dtype=np.float32)

        warped = cv2.warpAffine(
            pa_norm, warp_mat, (W_sz, W_sz),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        mask = cv2.warpAffine(
            np.full((W_sz, W_sz), 255, dtype=np.uint8), warp_mat, (W_sz, W_sz),
            flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
        ) > 0
        fg = mask & ((warped > 5) | (wb_norm > 5))
        ov = float(mask.sum()) / float(W_sz * W_sz)
        if int(fg.sum()) < 100:
            continue
        ncc = _safe_pearson_ncc(warped[fg], wb_norm[fg])
        _, smap = skimage_ssim(warped, wb_norm, data_range=255, win_size=7, full=True)
        sv = float(smap[fg].mean())
        if ncc > best_ncc:
            best_ncc, best_ssim, best_ov = ncc, sv, ov

    matched = bool(converged_any and best_ov >= 0.30 and best_ncc >= 0.85 and best_ssim >= 0.65)
    return matched, best_ncc, best_ssim, best_ov


def _metrics_row(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "Precision": round(100.0 * prec, 2),
        "Recall": round(100.0 * rec, 2),
        "FPR": round(100.0 * fpr, 2),
        "F1": round(100.0 * f1, 2),
    }


def main():
    t0 = time.time()
    bench_dir = V2_ROOT / "diagnostics" / "controlled_benchmark"
    bench_dir.mkdir(parents=True, exist_ok=True)
    tf_dir = bench_dir / "generated_transforms"
    tf_dir.mkdir(parents=True, exist_ok=True)

    fp_df = pd.read_csv(V2_ROOT / "diagnostics" / "corpus_fingerprints.csv")
    poses = np.load(V2_ROOT / "diagnostics" / "poses_u64.npy")
    thumbs = np.load(V2_ROOT / "diagnostics" / "thumbs32_f32.npy")

    rng = np.random.default_rng(2026)

    # 1. Select 30 distinct unaugmented rectangular native base images (15 fractured, 15 not fractured)
    rect_clean_mask = (
        (~fp_df["md5"].duplicated())
        & (fp_df["strict_decode_ok"])
        & (~fp_df["has_aug_suffix"])
        & (~fp_df["filename"].str.contains("rotated", case=False, na=False))
        & (~fp_df["is_square"])
        & (fp_df["width"] >= 256)
        & (fp_df["height"] >= 256)
    )
    selected_bases: List[int] = []
    for cls_name in ("fractured", "not fractured"):
        cand = np.where(rect_clean_mask & (fp_df["class"] == cls_name))[0]
        cand = cand.copy()
        rng.shuffle(cand)
        picked = []
        for idx in cand:
            # Ensure base scans are mutually distant (d_8x8 >= 10) and distinct stems
            ok = True
            for prev in picked:
                d8 = int(pairwise_full_8x8_distance(poses[idx : idx + 1], poses[prev : prev + 1])[0, 0])
                c = float(batch_max_d4_corr(thumbs[idx], thumbs[prev : prev + 1])[0])
                if d8 < 10 or c > 0.72 or fp_df.iloc[idx]["stem_v2"] == fp_df.iloc[prev]["stem_v2"]:
                    ok = False
                    break
            if ok:
                picked.append(int(idx))
                if len(picked) == 15:
                    break
        assert len(picked) == 15, f"Could not pick 15 distinct bases for {cls_name}"
        selected_bases.extend(picked)

    # 2. Construct 240 known-identity positive pairs (30 bases x 8 transforms)
    bench_pairs = []
    for b_num, base_idx in enumerate(selected_bases):
        rb = fp_df.iloc[base_idx]
        _, lum_base = decode_image_with_diagnostics(rb["full_path"])
        tfs = _apply_controlled_transforms(lum_base, b_num, tf_dir, f"B{b_num:02d}_id{int(rb['image_id'])}")
        for tname, tf_path in tfs:
            bench_pairs.append({
                "pair_tag": f"POS_B{b_num:02d}_{tname}",
                "truth": 1,
                "category": tname,
                "image_a_id": int(rb["image_id"]),
                "image_b_id": -1,
                "path_a": rb["full_path"],
                "path_b": str(tf_path),
            })

    # 3. Construct 240 distinct-scan negative pairs from clean native pool (>=224px)
    #    (80 hard same-class, 80 hard opposite-class, 80 random distinct)
    clean_pool = np.where(
        (~fp_df["md5"].duplicated())
        & (fp_df["strict_decode_ok"])
        & (~fp_df["has_aug_suffix"])
        & (~fp_df["filename"].str.contains("rotated", case=False, na=False))
        & (fp_df["width"] >= 224)
        & (fp_df["height"] >= 224)
    )[0]
    d8_pool = pairwise_full_8x8_distance(poses[clean_pool], poses[clean_pool])
    same_hard, opp_hard, rand_dist = [], [], []
    cls_arr = fp_df["class"].to_numpy()
    stem_arr = fp_df["stem_v2"].to_numpy()
    for i in range(len(clean_pool)):
        ia = int(clean_pool[i])
        corrs = batch_max_d4_corr(thumbs[ia], thumbs[clean_pool[i + 1 :]])
        for off, c in enumerate(corrs):
            j = i + 1 + off
            ib = int(clean_pool[j])
            if stem_arr[ia] == stem_arr[ib]:
                continue
            d8 = int(d8_pool[i, j])
            cf = float(c)
            same_c = (cls_arr[ia] == cls_arr[ib])
            if d8 >= 6 and same_c and 0.70 <= cf <= 0.87:
                same_hard.append((ia, ib, d8, cf))
            elif d8 >= 6 and (not same_c) and 0.65 <= cf <= 0.87:
                opp_hard.append((ia, ib, d8, cf))
            elif d8 >= 12 and cf < 0.65:
                rand_dist.append((ia, ib, d8, cf))

    rng.shuffle(same_hard)
    rng.shuffle(opp_hard)
    rng.shuffle(rand_dist)
    neg_sets = [
        ("NEG_hard_same_class", same_hard[:80]),
        ("NEG_hard_opp_class", opp_hard[:80]),
        ("NEG_random_distinct", rand_dist[:80]),
    ]
    for cat, items in neg_sets:
        assert len(items) == 80, f"Insufficient negatives for {cat}: {len(items)}"
        for k, (ia, ib, _, _) in enumerate(items):
            ra, rb = fp_df.iloc[ia], fp_df.iloc[ib]
            bench_pairs.append({
                "pair_tag": f"{cat}_{k:02d}",
                "truth": 0,
                "category": cat,
                "image_a_id": int(ra["image_id"]),
                "image_b_id": int(rb["image_id"]),
                "path_a": ra["full_path"],
                "path_b": rb["full_path"],
            })

    print(f"[1/2] Benchmarking 7 methods on {len(bench_pairs)} pairs (240 controlled positives + 240 negatives)...")
    res_rows = []
    for idx, bp in enumerate(bench_pairs, start=1):
        _, la = decode_image_with_diagnostics(bp["path_a"])
        _, lb = decode_image_with_diagnostics(bp["path_b"])
        pa = compute_d4_pose_hashes(la)[None, :]
        pb = compute_d4_pose_hashes(lb)[None, :]
        d8_val = int(pairwise_full_8x8_distance(pa, pb)[0, 0])

        res_full, _ = verify_image_pair(bp["path_a"], bp["path_b"], d_full_8x8=d8_val, return_viz_payload=False)
        orb_geom = _orb_ransac_geom_only(la, lb)
        ecc_match, ecc_ncc, ecc_ssim, ecc_ov = _d4_ecc_direct_reg(la, lb)

        sift_geom_only = bool(
            res_full.same_md5
            or (res_full.strict_decode_both_ok and res_full.same_strict_pixel_bt601)
            or (
                res_full.n_inliers >= 12
                and res_full.ransac_inlier_ratio >= 0.45
                and res_full.inlier_grid_cells_4x4 >= 4
                and res_full.inlier_hull_area_frac >= 0.05
                and res_full.inlier_interior_frac >= 0.70
                and 0.25 <= res_full.scale_norm_to_dims <= 4.0
                and res_full.overlap_min_frac >= 0.30
                and res_full.reproj_rmse_norm <= 0.025
            )
        )
        full_pipe = bool(res_full.evidence_tier in ("CONFIRMED_IDENTITY", "VERIFIED_CANDIDATE"))

        res_rows.append({
            **bp,
            "d8": d8_val,
            "d4_best_ssim": round(res_full.d4_best_ssim, 4),
            "d4_best_ncc": round(res_full.d4_best_ncc, 4),
            "sift_inliers": res_full.n_inliers,
            "sift_grid4": res_full.inlier_grid_cells_4x4,
            "reg_ssim": round(res_full.reg_ssim, 4),
            "reg_ncc": round(res_full.reg_ncc, 4),
            "reg_grad_ncc": round(res_full.reg_grad_ncc, 4),
            "ecc_ncc": round(ecc_ncc, 4),
            "ecc_ssim": round(ecc_ssim, 4),
            "evidence_tier": res_full.evidence_tier,
            "pred_dHash_le_5": int(d8_val <= 5),
            "pred_dHash_le_0": int(d8_val <= 0),
            "pred_D4_WholeFrame": int(res_full.d4_best_ncc >= 0.85 and res_full.d4_best_ssim >= 0.70),
            "pred_ORB_RANSAC_GeomOnly": int(orb_geom),
            "pred_SIFT_RANSAC_GeomOnly": int(sift_geom_only),
            "pred_D4_ECC_DirectReg": int(ecc_match),
            "pred_Full_SIFT_Reg_SSIM_NCC": int(full_pipe),
        })
        if idx % 120 == 0 or idx == len(bench_pairs):
            print(f"  Evaluated {idx}/{len(bench_pairs)} ({time.time() - t0:.1f}s)")

    df = pd.DataFrame(res_rows)
    df.to_csv(bench_dir / "controlled_benchmark_results.csv", index=False)

    methods = [
        "pred_dHash_le_5",
        "pred_dHash_le_0",
        "pred_D4_WholeFrame",
        "pred_ORB_RANSAC_GeomOnly",
        "pred_SIFT_RANSAC_GeomOnly",
        "pred_D4_ECC_DirectReg",
        "pred_Full_SIFT_Reg_SSIM_NCC",
    ]
    y_true = df["truth"].to_numpy()
    summary_rows = []
    for mcol in methods:
        m = _metrics_row(y_true, df[mcol].to_numpy())
        m["Method"] = mcol.replace("pred_", "")
        # Break out FPR specifically on hard negatives (first 160 negatives)
        hard_neg = df[df["category"].isin(["NEG_hard_same_class", "NEG_hard_opp_class"])]
        m["HardNeg_FP"] = int(hard_neg[mcol].sum())
        m["HardNeg_FPR_pct"] = round(100.0 * float(hard_neg[mcol].mean()), 2)
        summary_rows.append(m)
    sum_df = pd.DataFrame(summary_rows)[
        ["Method", "Precision", "Recall", "FPR", "HardNeg_FPR_pct", "F1", "TP", "FP", "TN", "FN"]
    ]
    sum_df.to_csv(bench_dir / "method_comparison_summary.csv", index=False)

    # Recall by transformation category (240 positives = 30 per transform)
    pos_df = df[df["truth"] == 1]
    tf_rows = []
    for tf_name, g in pos_df.groupby("category"):
        row = {"Transform": tf_name, "N": len(g)}
        for mcol in methods:
            row[mcol.replace("pred_", "")] = round(100.0 * float(g[mcol].mean()), 1)
        tf_rows.append(row)
    tf_df = pd.DataFrame(tf_rows)
    tf_df.to_csv(bench_dir / "recall_by_transformation.csv", index=False)

    # Save any false-positive / flagged negative details for manual inspection
    fp_cases = df[(df["truth"] == 0) & (
        (df["pred_Full_SIFT_Reg_SSIM_NCC"] == 1)
        | (df["pred_SIFT_RANSAC_GeomOnly"] == 1)
        | (df["pred_ORB_RANSAC_GeomOnly"] == 1)
        | (df["pred_D4_ECC_DirectReg"] == 1)
    )]
    fp_cases.to_csv(bench_dir / "flagged_negative_cases.csv", index=False)

    md_lines = [
        "# BFMRX Revision v2 — Controlled Radiograph-Identity Benchmark",
        "",
        "*(Evaluated on `30` distinct unaugmented rectangular BFMRX originals × `8` controlled transformations "
        "= `240` known-identity pairs, plus `240` distinct-scan negatives including `160` high-correlation hard negatives. "
        "Measures technical verification capability under controlled perturbations; does NOT by itself establish ground-truth "
        "prevalence for naturally occurring pairs in BFMRX.)*",
        "",
        "## 1. Overall Method Comparison (`N = 480`: 240 Positives / 240 Negatives)",
        "```text",
        sum_df.to_string(index=False),
        "```",
        "",
        "## 2. Recall (%) by Controlled Transformation (`N = 30` base scans each)",
        "```text",
        tf_df.to_string(index=False),
        "```",
        "",
        "## 3. Flagged Negative Cases Requiring Audit",
        f"- Total natural negative pairs flagged by at least one geometric/registration method (`ORB`, `SIFT_GeomOnly`, `ECC`, or `Full_Pipeline`): `{len(fp_cases)}` (saved in [flagged_negative_cases.csv](file://{bench_dir / 'flagged_negative_cases.csv'})).",
    ]
    (bench_dir / "CONTROLLED_BENCHMARK_REPORT.md").write_text("\n".join(md_lines) + "\n")
    print("[2/2] Controlled benchmark complete ->", bench_dir / "CONTROLLED_BENCHMARK_REPORT.md")


if __name__ == "__main__":
    main()
