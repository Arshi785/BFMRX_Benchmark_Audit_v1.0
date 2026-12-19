"""
Three-Level Mathematical & Geometric Image Verification (BFMRX Revision v2).

Level 1: Exact File MD5 & Decoded BT.601 Pixel SHA-256 Identity.
Level 2: Reflection-Aware SIFT Feature Matching + Similarity RANSAC Geometry
         (both native aspect and square-normalized un-squash for Kaggle 224x224
         aspect-distorted copies), capturing inlier counts, inlier ratio,
         spatial spread (hull area, 4x4 grid cells, foreground interior fraction),
         reprojection RMSE, and overlapping image area.
Level 3: Post-Registration Structural Similarity (SSIM, NCC, normalized Sobel
         gradient NCC, zero-mean unit-variance RMSE) strictly evaluated on the
         warped overlapping original full-resolution radiographs, alongside
         whole-frame D4 alignment diagnostics.

IMPORTANT METHODOLOGICAL BOUNDARY:
- Geometric verification must run on ORIGINAL image files, never rendered montages.
- Strong geometric correspondence supports that two images derive from the same
  radiograph, NOT patient-level independence or identical acquisition timestamps.
- Evidence thresholds below distinguish verified candidates from unresolved or
  uncertain pairs pending calibration against independently reviewed examples.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity as skimage_ssim

from .correlation import aspect_ratio_min_diff
from .decoding import decode_image_with_diagnostics


@dataclass
class GeometricResult:
    """Quantitative Level 1–3 verification record for an ordered pair (A -> B)."""

    strict_decode_both_ok: bool
    dims_a: str
    dims_b: str
    same_md5: bool
    same_strict_pixel_bt601: bool

    # Level 2: Keypoints, RANSAC transform & spatial distribution
    transform_mode: str  # exact_identity | native_similarity | aspect_normalized_similarity | none
    reflected: bool
    n_kp_a: int
    n_kp_b: int
    n_good_matches: int
    n_inliers: int
    ransac_inlier_ratio: float
    scale_x: float
    scale_y: float
    scale_norm_to_dims: float
    rotation_deg: float
    tx: float
    ty: float
    reproj_rmse_px: float
    reproj_rmse_norm: float
    inlier_bbox_area_frac: float
    inlier_hull_area_frac: float
    inlier_grid_cells_4x4: int
    inlier_interior_frac: float
    overlap_frac_a: float
    overlap_frac_b: float
    overlap_min_frac: float
    overlap_fg_pixels: int

    # Level 3: Post-registration overlap similarity (evaluated on native pixels)
    reg_ssim: float
    reg_ncc: float
    reg_grad_ncc: float
    reg_znorm_rmse: float

    # Diagnostic whole-image D4 alignment (without spatial warping)
    d4_best_pose: int
    d4_best_ssim: float
    d4_best_ncc: float

    # Evidence classification
    evidence_tier: str
    evidence_notes: str


def _create_sift() -> cv2.SIFT:
    return cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.015, edgeThreshold=15)


def _extract_sift_scaled(lum: np.ndarray, sift: cv2.SIFT) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Extract SIFT descriptors on resolution-normalized canvas (upscaling tiny <200px
    images cleanly to >=224px short edge, capping huge >1200px images at 0.5x),
    returning coordinates mapped strictly back into original image pixel space.
    """
    h, w = lum.shape
    min_dim, max_dim = min(h, w), max(h, w)
    if min_dim < 200:
        s = 224.0 / float(min_dim)
    elif max_dim > 1200:
        s = 0.5
    else:
        s = 1.0
    work = cv2.resize(lum, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_LINEAR) if s != 1.0 else lum
    kps, des = sift.detectAndCompute(work, None)
    if des is None or len(kps) == 0:
        return np.empty((0, 2), dtype=np.float32), None
    pts = np.asarray([k.pt for k in kps], dtype=np.float32) / float(s)
    return pts, des


def _match_sift_bidirectional(des_a: np.ndarray, des_b: np.ndarray, bf: cv2.BFMatcher) -> list[tuple[int, int]]:
    """Bidirectional Lowe ratio test (0.80 / 0.85), falling back to 0.78 forward Lowe if <4 mutual."""
    knn_ab = bf.knnMatch(des_a, des_b, k=2)
    good_ab = {
        (p[0].queryIdx, p[0].trainIdx)
        for p in knn_ab
        if len(p) == 2 and p[0].distance < 0.80 * p[1].distance
    }
    knn_ba = bf.knnMatch(des_b, des_a, k=2)
    good_ba = {
        (p[0].trainIdx, p[0].queryIdx)
        for p in knn_ba
        if len(p) == 2 and p[0].distance < 0.85 * p[1].distance
    }
    matches = sorted(good_ab & good_ba)
    if len(matches) < 4:
        matches = [
            (p[0].queryIdx, p[0].trainIdx)
            for p in knn_ab
            if len(p) == 2 and p[0].distance < 0.78 * p[1].distance
        ]
    return matches


def _safe_pearson_ncc(arr_a: np.ndarray, arr_b: np.ndarray) -> float:
    if arr_a.size < 16:
        return 0.0
    va = arr_a.astype(np.float64).ravel()
    vb = arr_b.astype(np.float64).ravel()
    va = va - va.mean()
    vb = vb - vb.mean()
    den = math.sqrt(float((va * va).sum() * (vb * vb).sum()))
    return float((va * vb).sum() / den) if den > 1e-12 else 0.0


def _evaluate_registered_metrics(
    src_lum: np.ndarray,
    lum_b: np.ndarray,
    M_orig: np.ndarray,
) -> Tuple[float, float, float, float, float, float, float, int, np.ndarray]:
    """
    Warp `src_lum` (already flipped if `reflected=True`) via `M_orig` onto original `lum_b`
    and evaluate overlap fractions, SSIM, NCC, common-scale Sobel gradient NCC, and Z-norm RMSE.
    """
    ha, wa = src_lum.shape
    hb, wb = lum_b.shape
    sx = float(math.hypot(M_orig[0, 0], M_orig[1, 0]))
    sy = float(math.hypot(M_orig[0, 1], M_orig[1, 1]))
    det_scale_sq = max(abs(float(M_orig[0, 0] * M_orig[1, 1] - M_orig[0, 1] * M_orig[1, 0])), 1e-9)

    warped_a = cv2.warpAffine(
        src_lum, M_orig, (wb, hb), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    mask_w = cv2.warpAffine(
        np.full((ha, wa), 255, dtype=np.uint8), M_orig, (wb, hb),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    ) > 0
    fg_sw = cv2.warpAffine(
        (src_lum > 5).astype(np.uint8) * 255, M_orig, (wb, hb),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    ) > 0

    ov_geom_area = float(mask_w.sum())
    ov_frac_b = ov_geom_area / float(wb * hb)
    ov_frac_a = ov_geom_area / max(float(wa * ha) * det_scale_sq, 1.0)
    min_ov = min(ov_frac_a, ov_frac_b)

    overlap_fg = mask_w & (fg_sw | (lum_b > 5))
    fg_px = int(overlap_fg.sum())
    if fg_px < 100:
        return ov_frac_a, ov_frac_b, min_ov, fg_px, 0.0, 0.0, 0.0, 2.0, overlap_fg

    va = warped_a[overlap_fg].astype(np.float64)
    vb = lum_b[overlap_fg].astype(np.float64)
    reg_ncc = _safe_pearson_ncc(va, vb)

    va_std = float(va.std())
    vb_std = float(vb.std())
    if va_std > 1e-6 and vb_std > 1e-6:
        za = (va - va.mean()) / va_std
        zb = (vb - vb.mean()) / vb_std
        znorm_rmse = float(math.sqrt(float(np.mean((za - zb) ** 2))))
    else:
        znorm_rmse = 2.0

    # Evaluate Sobel gradient NCC at capped common resolution (<= 384px long edge) so blur/scale mismatch doesn't suppress true gradient matches
    cap_scale = min(1.0, 384.0 / float(max(wb, hb)))
    if cap_scale < 1.0:
        cw, ch = max(16, int(round(wb * cap_scale))), max(16, int(round(hb * cap_scale)))
        wa_g = cv2.resize(warped_a, (cw, ch), interpolation=cv2.INTER_AREA)
        wb_g = cv2.resize(lum_b, (cw, ch), interpolation=cv2.INTER_AREA)
        mw_g = cv2.resize(mask_w.astype(np.uint8) * 255, (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
        ofg_g = cv2.resize(overlap_fg.astype(np.uint8) * 255, (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
    else:
        wa_g, wb_g, mw_g, ofg_g = warped_a, lum_b, mask_w, overlap_fg

    vg = (cv2.erode(mw_g.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ofg_g
    if int(vg.sum()) >= 100:
        gm_a = np.hypot(cv2.Sobel(wa_g, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(wa_g, cv2.CV_64F, 0, 1, ksize=3))
        gm_b = np.hypot(cv2.Sobel(wb_g, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(wb_g, cv2.CV_64F, 0, 1, ksize=3))
        reg_grad_ncc = _safe_pearson_ncc(gm_a[vg], gm_b[vg])
    else:
        reg_grad_ncc = 0.0

    ys_o, xs_o = np.where(mask_w)
    y0, y1 = int(ys_o.min()), int(ys_o.max()) + 1
    x0, x1 = int(xs_o.min()), int(xs_o.max()) + 1
    if (y1 - y0) >= 15 and (x1 - x0) >= 15:
        h_box, w_box = y1 - y0, x1 - x0
        win = min(7, h_box if h_box % 2 == 1 else h_box - 1, w_box if w_box % 2 == 1 else w_box - 1)
        win = max(3, win)
        _, smap = skimage_ssim(warped_a[y0:y1, x0:x1], lum_b[y0:y1, x0:x1], data_range=255, win_size=win, full=True)
        sub_mask = overlap_fg[y0:y1, x0:x1]
        reg_ssim = float(smap[sub_mask].mean()) if sub_mask.any() else float(smap.mean())
    else:
        reg_ssim = 0.0

    return ov_frac_a, ov_frac_b, min_ov, fg_px, reg_ssim, reg_ncc, reg_grad_ncc, znorm_rmse, overlap_fg


def _fit_similarity_pass(
    lum_a: np.ndarray,
    lum_b: np.ndarray,
    transform_mode: str,
    sift: cv2.SIFT,
    bf: cv2.BFMatcher,
    norm_size: Optional[int] = None,
) -> Optional[dict]:
    """
    Shared geometric RANSAC pass over both reflected=False and reflected=True.
    If `norm_size` is set (square aspect-un-squash), RANSAC fits in `(norm_size, norm_size)`
    space and lifts `M` cleanly back to original `(wa, ha) -> (wb, hb)` coordinates before
    computing reprojection errors and Level 3 metrics.
    """
    ha, wa = lum_a.shape
    hb, wb = lum_b.shape
    if norm_size is not None:
        work_a = cv2.resize(lum_a, (norm_size, norm_size), interpolation=cv2.INTER_LINEAR)
        work_b = cv2.resize(lum_b, (norm_size, norm_size), interpolation=cv2.INTER_LINEAR)
        sx_a, sy_a = norm_size / float(wa), norm_size / float(ha)
        sx_b, sy_b = norm_size / float(wb), norm_size / float(hb)
    else:
        work_a, work_b = lum_a, lum_b
        sx_a = sy_a = sx_b = sy_b = 1.0

    pts_b_work, des_b = _extract_sift_scaled(work_b, sift)
    if des_b is None or len(pts_b_work) < 4:
        return None
    n_kp_b = len(pts_b_work)

    erode_k = np.ones((5, 5), np.uint8)
    fg_a = cv2.erode((lum_a > 5).astype(np.uint8), erode_k)
    fg_b = cv2.erode((lum_b > 5).astype(np.uint8), erode_k)

    best_cand = None
    best_rank = (-1, -1.0, -1.0)
    hw_b, ww_b = work_b.shape
    reproj_th = max(3.0, 0.025 * float(min(ww_b, hw_b)))

    for reflected in (False, True):
        src_work = np.fliplr(work_a) if reflected else work_a
        src_lum_orig = np.fliplr(lum_a) if reflected else lum_a
        src_fg_orig = np.fliplr(fg_a) if reflected else fg_a

        pts_a_work, des_a = _extract_sift_scaled(src_work, sift)
        if des_a is None or len(pts_a_work) < 4:
            continue
        n_kp_a = len(pts_a_work)

        matches = _match_sift_bidirectional(des_a, des_b, bf)
        if len(matches) < 4:
            continue

        sp_w = np.asarray([pts_a_work[i] for i, _ in matches], dtype=np.float32)
        dp_w = np.asarray([pts_b_work[j] for _, j in matches], dtype=np.float32)

        M_w, inl_mask = cv2.estimateAffinePartial2D(
            sp_w, dp_w, method=cv2.RANSAC,
            ransacReprojThreshold=reproj_th, maxIters=5000, confidence=0.999,
        )
        if M_w is None or inl_mask is None:
            continue
        inl = inl_mask.ravel().astype(bool)
        n_inl = int(inl.sum())
        if n_inl < 4:
            continue

        # Map M_w cleanly into original pixel coordinates: M_orig = inv(S_b) @ M_w @ S_a
        S_a = np.array([[sx_a, 0.0, 0.0], [0.0, sy_a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        S_b_inv = np.array([[1.0 / sx_b, 0.0, 0.0], [0.0, 1.0 / sy_b, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        M_w_3x3 = np.vstack([M_w.astype(np.float64), [0.0, 0.0, 1.0]])
        M_orig = np.einsum("ij,jk,kl->il", S_b_inv, M_w_3x3, S_a)[:2, :]

        scale_x = float(math.hypot(M_orig[0, 0], M_orig[1, 0]))
        scale_y = float(math.hypot(M_orig[0, 1], M_orig[1, 1]))
        # Normalized scale factor relative to square-root canvas area ratio
        area_ratio_scale = math.sqrt(max(scale_x * scale_y, 1e-12)) * math.sqrt(float(wa * ha) / float(wb * hb))
        if not (0.20 <= area_ratio_scale <= 5.0):
            continue

        # Map matched points cleanly back to original pixel space for error & spatial coverage checks
        sp_orig = np.column_stack([sp_w[inl, 0] / sx_a, sp_w[inl, 1] / sy_a]).astype(np.float64)
        dp_orig = np.column_stack([dp_w[inl, 0] / sx_b, dp_w[inl, 1] / sy_b]).astype(np.float64)
        pred_b = np.einsum("ij,kj->ik", sp_orig, M_orig[:, :2]) + M_orig[:, 2]
        errs = np.linalg.norm(pred_b - dp_orig, axis=1)
        rmse_px = float(np.sqrt(np.mean(errs ** 2)))
        rmse_norm = rmse_px / float(min(wb, hb))

        xs, ys = dp_orig[:, 0], dp_orig[:, 1]
        bbox_frac = float((xs.max() - xs.min()) * (ys.max() - ys.min())) / float(wb * hb)
        hull = cv2.convexHull(dp_orig.astype(np.float32))
        hull_frac = float(cv2.contourArea(hull)) / float(wb * hb)
        gx = np.clip((xs / float(wb) * 4.0).astype(int), 0, 3)
        gy = np.clip((ys / float(hb) * 4.0).astype(int), 0, 3)
        grid_cells = len(set(zip(gx.tolist(), gy.tolist())))

        ixa = np.clip(np.round(sp_orig[:, 0]).astype(int), 0, wa - 1)
        iya = np.clip(np.round(sp_orig[:, 1]).astype(int), 0, ha - 1)
        ixb = np.clip(np.round(dp_orig[:, 0]).astype(int), 0, wb - 1)
        iyb = np.clip(np.round(dp_orig[:, 1]).astype(int), 0, hb - 1)
        interior_frac = float(np.mean((src_fg_orig[iya, ixa] > 0) & (fg_b[iyb, ixb] > 0)))

        ov_a, ov_b, min_ov, fg_px, reg_ssim, reg_ncc, reg_gncc, z_rmse, _ = _evaluate_registered_metrics(
            src_lum_orig, lum_b, M_orig
        )

        rot_deg = float(math.degrees(math.atan2(M_w[1, 0], M_w[0, 0])))
        cand = {
            "transform_mode": transform_mode,
            "reflected": reflected,
            "n_kp_a": n_kp_a,
            "n_kp_b": n_kp_b,
            "n_good_matches": len(matches),
            "n_inliers": n_inl,
            "ransac_inlier_ratio": float(n_inl / len(matches)),
            "scale_x": scale_x,
            "scale_y": scale_y,
            "scale_norm_to_dims": float(area_ratio_scale),
            "rotation_deg": rot_deg,
            "tx": float(M_orig[0, 2]),
            "ty": float(M_orig[1, 2]),
            "reproj_rmse_px": rmse_px,
            "reproj_rmse_norm": rmse_norm,
            "inlier_bbox_area_frac": bbox_frac,
            "inlier_hull_area_frac": hull_frac,
            "inlier_grid_cells_4x4": grid_cells,
            "inlier_interior_frac": interior_frac,
            "overlap_frac_a": ov_a,
            "overlap_frac_b": ov_b,
            "overlap_min_frac": min_ov,
            "overlap_fg_pixels": fg_px,
            "reg_ssim": reg_ssim,
            "reg_ncc": reg_ncc,
            "reg_grad_ncc": reg_gncc,
            "reg_znorm_rmse": z_rmse,
            "M_orig": M_orig,
            "inliers_a": sp_orig,
            "inliers_b": dp_orig,
            "src_lum_orig": src_lum_orig,
        }
        rank = _candidate_rank(cand)
        if rank > best_rank:
            best_rank = rank
            best_cand = cand
    return best_cand


def _candidate_rank(cand: dict) -> tuple:
    """Shared ranking prioritizing spatially spread, structurally consistent fits."""
    valid_spread = (
        cand["inlier_grid_cells_4x4"] >= 4
        and cand["inlier_hull_area_frac"] >= 0.05
        and cand["overlap_min_frac"] >= 0.25
    )
    return (
        1 if valid_spread else 0,
        float(cand["n_inliers"]) * max(float(cand["inlier_interior_frac"]), 0.1),
        float(cand["reg_ncc"]),
    )


def compute_d4_whole_image_similarity(lum_a: np.ndarray, lum_b: np.ndarray) -> Tuple[int, float, float]:
    """
    Evaluate whole-frame 8-pose D4 structural similarity (resized directly to B's grid,
    capped at 512px long edge for consistent runtime on 2000px+ scans) strictly as a
    diagnostic reference without spatial crop/angle fitting.
    """
    hb0, wb0 = lum_b.shape
    scale = min(1.0, 512.0 / float(max(wb0, hb0)))
    if scale < 1.0:
        wb = max(16, int(round(wb0 * scale)))
        hb = max(16, int(round(hb0 * scale)))
        ref_b = cv2.resize(lum_b, (wb, hb), interpolation=cv2.INTER_AREA)
    else:
        wb, hb = wb0, hb0
        ref_b = lum_b
    best_ncc = -1.0
    best_ssim = 0.0
    best_pose = 0
    idx = 0
    win = min(7, hb if hb % 2 == 1 else hb - 1, wb if wb % 2 == 1 else wb - 1)
    win = max(3, win)
    for base in (lum_a, np.fliplr(lum_a)):
        for k in range(4):
            pose = np.rot90(base, k) if k > 0 else base
            resized = cv2.resize(pose, (wb, hb), interpolation=cv2.INTER_AREA if (pose.shape[0] > hb or pose.shape[1] > wb) else cv2.INTER_LINEAR) if pose.shape != (hb, wb) else pose
            ncc = _safe_pearson_ncc(resized, ref_b)
            sv = float(skimage_ssim(resized, ref_b, data_range=255, win_size=win))
            if ncc > best_ncc:
                best_ncc = ncc
                best_ssim = sv
                best_pose = idx
            idx += 1
    return best_pose, best_ssim, best_ncc


def classify_evidence_tier(
    res: GeometricResult,
    d_full_8x8: Optional[int] = None,
    supporting_d4_corr: Optional[float] = None,
) -> Tuple[str, str]:
    """
    Assign objective verification evidence bucket without guessing human truth:
      - CONFIRMED_IDENTITY: Level 1 exact file MD5 or strictly decoded BT.601 pixel SHA-256 match.
      - VERIFIED_CANDIDATE: Strong Level 2 RANSAC geometry + spatial spread + Level 3 post-registration similarity.
      - UNRESOLVED: High perceptual/D4 similarity OR partial geometric overlap lacking full consensus.
      - UNCERTAIN_LOW_CORRESPONDENCE: Insufficient geometric/perceptual correspondence.
    """
    if res.same_md5:
        return "CONFIRMED_IDENTITY", "Level 1 exact byte identity (identical MD5)."
    if res.strict_decode_both_ok and res.same_strict_pixel_bt601:
        return "CONFIRMED_IDENTITY", "Level 1 exact decoded BT.601 pixel identity."

    strong_geom = (
        res.n_inliers >= 12
        and res.ransac_inlier_ratio >= 0.45
        and res.inlier_grid_cells_4x4 >= 4
        and res.inlier_hull_area_frac >= 0.05
        and res.inlier_interior_frac >= 0.70
        and 0.25 <= res.scale_norm_to_dims <= 4.0
        and res.overlap_min_frac >= 0.30
        and res.reproj_rmse_norm <= 0.025
        and res.reg_ncc >= 0.85
        and res.reg_ssim >= 0.65
        and res.reg_grad_ncc >= 0.55
    )
    if strong_geom:
        return (
            "VERIFIED_CANDIDATE",
            f"Level 2+3 geometric match ({res.transform_mode}, inliers={res.n_inliers}, "
            f"grid4={res.inlier_grid_cells_4x4}, NCC={res.reg_ncc:.3f}, SSIM={res.reg_ssim:.3f}).",
        )

    high_perceptual = (
        (d_full_8x8 is not None and d_full_8x8 <= 5)
        or (supporting_d4_corr is not None and supporting_d4_corr >= 0.85)
        or (res.d4_best_ncc >= 0.85 and res.d4_best_ssim >= 0.60)
    )
    partial_geom = (
        res.n_inliers >= 6
        and res.inlier_grid_cells_4x4 >= 3
        and res.reg_ncc >= 0.65
    )
    if high_perceptual or partial_geom:
        return (
            "UNRESOLVED",
            f"High perceptual or partial geometric signal only (inliers={res.n_inliers}, "
            f"NCC={res.reg_ncc:.3f}, D4_NCC={res.d4_best_ncc:.3f}); requires human/adjudication review.",
        )

    return (
        "UNCERTAIN_LOW_CORRESPONDENCE",
        f"Low geometric and structural correspondence (inliers={res.n_inliers}, "
        f"NCC={res.reg_ncc:.3f}, D4_NCC={res.d4_best_ncc:.3f}).",
    )


def verify_image_pair(
    path_a: str | Path,
    path_b: str | Path,
    d_full_8x8: Optional[int] = None,
    supporting_d4_corr: Optional[float] = None,
    return_viz_payload: bool = False,
) -> Tuple[GeometricResult, Optional[Dict[str, object]]]:
    """
    Execute full three-level verification on ORIGINAL image files (`path_a`, `path_b`).
    """
    cv2.setRNGSeed(0)  # RANSAC draws must not depend on which pairs ran earlier
    rec_a, lum_a = decode_image_with_diagnostics(path_a)
    rec_b, lum_b = decode_image_with_diagnostics(path_b)
    if lum_a is None or lum_b is None:
        raise ValueError(f"Unable to decode original image pair: {path_a}, {path_b}")

    ha, wa = lum_a.shape
    hb, wb = lum_b.shape
    strict_both = bool(rec_a.strict_decode_ok and rec_b.strict_decode_ok)
    same_md5 = bool(rec_a.md5 == rec_b.md5)
    same_px = bool(strict_both and rec_a.strict_pixel_sha256_bt601 == rec_b.strict_pixel_sha256_bt601)

    d4_pose, d4_ssim, d4_ncc = compute_d4_whole_image_similarity(lum_a, lum_b)

    # Short-circuit exact identity for Level 1 while still supplying clean identity overlay
    if same_md5 or same_px:
        M_id = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        res = GeometricResult(
            strict_decode_both_ok=strict_both,
            dims_a=f"{wa}x{ha}",
            dims_b=f"{wb}x{hb}",
            same_md5=same_md5,
            same_strict_pixel_bt601=same_px,
            transform_mode="exact_identity",
            reflected=False,
            n_kp_a=0,
            n_kp_b=0,
            n_good_matches=0,
            n_inliers=0,
            ransac_inlier_ratio=1.0,
            scale_x=1.0,
            scale_y=1.0,
            scale_norm_to_dims=1.0,
            rotation_deg=0.0,
            tx=0.0,
            ty=0.0,
            reproj_rmse_px=0.0,
            reproj_rmse_norm=0.0,
            inlier_bbox_area_frac=1.0,
            inlier_hull_area_frac=1.0,
            inlier_grid_cells_4x4=16,
            inlier_interior_frac=1.0,
            overlap_frac_a=1.0,
            overlap_frac_b=1.0,
            overlap_min_frac=1.0,
            overlap_fg_pixels=int(ha * wa),
            reg_ssim=1.0,
            reg_ncc=1.0,
            reg_grad_ncc=1.0,
            reg_znorm_rmse=0.0,
            d4_best_pose=d4_pose,
            d4_best_ssim=d4_ssim,
            d4_best_ncc=d4_ncc,
            evidence_tier="",
            evidence_notes="",
        )
        tier, notes = classify_evidence_tier(res, d_full_8x8, supporting_d4_corr)
        res.evidence_tier = tier
        res.evidence_notes = notes
        payload = {
            "lum_a": lum_a,
            "lum_b": lum_b,
            "src_lum_orig": lum_a,
            "M_orig": M_id,
            "inliers_a": np.empty((0, 2), dtype=np.float64),
            "inliers_b": np.empty((0, 2), dtype=np.float64),
        } if return_viz_payload else None
        return res, payload

    sift = _create_sift()
    bf = cv2.BFMatcher(cv2.NORM_L2)
    cand = _fit_similarity_pass(lum_a, lum_b, "native_similarity", sift, bf, norm_size=None)

    # For aspect-squashed copies (e.g. 224x224 vs rectangular X-ray), also test square-normalized SIFT
    ar_diff = aspect_ratio_min_diff(wa, ha, wb, hb)
    if ar_diff > 0.03:
        cand_sq = _fit_similarity_pass(lum_a, lum_b, "aspect_normalized_similarity", sift, bf, norm_size=336)
        if cand_sq is not None:
            if cand is None or _candidate_rank(cand_sq) > _candidate_rank(cand):
                cand = cand_sq

    if cand is None:
        pts_a0, _ = _extract_sift_scaled(lum_a, sift)
        pts_b0, _ = _extract_sift_scaled(lum_b, sift)
        res = GeometricResult(
            strict_decode_both_ok=strict_both,
            dims_a=f"{wa}x{ha}",
            dims_b=f"{wb}x{hb}",
            same_md5=False,
            same_strict_pixel_bt601=False,
            transform_mode="none",
            reflected=False,
            n_kp_a=len(pts_a0),
            n_kp_b=len(pts_b0),
            n_good_matches=0,
            n_inliers=0,
            ransac_inlier_ratio=0.0,
            scale_x=0.0,
            scale_y=0.0,
            scale_norm_to_dims=0.0,
            rotation_deg=0.0,
            tx=0.0,
            ty=0.0,
            reproj_rmse_px=float("inf"),
            reproj_rmse_norm=1.0,
            inlier_bbox_area_frac=0.0,
            inlier_hull_area_frac=0.0,
            inlier_grid_cells_4x4=0,
            inlier_interior_frac=0.0,
            overlap_frac_a=0.0,
            overlap_frac_b=0.0,
            overlap_min_frac=0.0,
            overlap_fg_pixels=0,
            reg_ssim=0.0,
            reg_ncc=0.0,
            reg_grad_ncc=0.0,
            reg_znorm_rmse=2.0,
            d4_best_pose=d4_pose,
            d4_best_ssim=d4_ssim,
            d4_best_ncc=d4_ncc,
            evidence_tier="",
            evidence_notes="",
        )
        tier, notes = classify_evidence_tier(res, d_full_8x8, supporting_d4_corr)
        res.evidence_tier = tier
        res.evidence_notes = notes
        payload = {
            "lum_a": lum_a,
            "lum_b": lum_b,
            "src_lum_orig": lum_a,
            "M_orig": None,
            "inliers_a": np.empty((0, 2), dtype=np.float64),
            "inliers_b": np.empty((0, 2), dtype=np.float64),
        } if return_viz_payload else None
        return res, payload

    res = GeometricResult(
        strict_decode_both_ok=strict_both,
        dims_a=f"{wa}x{ha}",
        dims_b=f"{wb}x{hb}",
        same_md5=False,
        same_strict_pixel_bt601=False,
        transform_mode=cand["transform_mode"],
        reflected=bool(cand["reflected"]),
        n_kp_a=int(cand["n_kp_a"]),
        n_kp_b=int(cand["n_kp_b"]),
        n_good_matches=int(cand["n_good_matches"]),
        n_inliers=int(cand["n_inliers"]),
        ransac_inlier_ratio=float(cand["ransac_inlier_ratio"]),
        scale_x=float(cand["scale_x"]),
        scale_y=float(cand["scale_y"]),
        scale_norm_to_dims=float(cand["scale_norm_to_dims"]),
        rotation_deg=float(cand["rotation_deg"]),
        tx=float(cand["tx"]),
        ty=float(cand["ty"]),
        reproj_rmse_px=float(cand["reproj_rmse_px"]),
        reproj_rmse_norm=float(cand["reproj_rmse_norm"]),
        inlier_bbox_area_frac=float(cand["inlier_bbox_area_frac"]),
        inlier_hull_area_frac=float(cand["inlier_hull_area_frac"]),
        inlier_grid_cells_4x4=int(cand["inlier_grid_cells_4x4"]),
        inlier_interior_frac=float(cand["inlier_interior_frac"]),
        overlap_frac_a=float(cand["overlap_frac_a"]),
        overlap_frac_b=float(cand["overlap_frac_b"]),
        overlap_min_frac=float(cand["overlap_min_frac"]),
        overlap_fg_pixels=int(cand["overlap_fg_pixels"]),
        reg_ssim=float(cand["reg_ssim"]),
        reg_ncc=float(cand["reg_ncc"]),
        reg_grad_ncc=float(cand["reg_grad_ncc"]),
        reg_znorm_rmse=float(cand["reg_znorm_rmse"]),
        d4_best_pose=d4_pose,
        d4_best_ssim=d4_ssim,
        d4_best_ncc=d4_ncc,
        evidence_tier="",
        evidence_notes="",
    )
    tier, notes = classify_evidence_tier(res, d_full_8x8, supporting_d4_corr)
    res.evidence_tier = tier
    res.evidence_notes = notes
    payload = {
        "lum_a": lum_a,
        "lum_b": lum_b,
        "src_lum_orig": cand["src_lum_orig"],
        "M_orig": cand["M_orig"],
        "inliers_a": cand["inliers_a"],
        "inliers_b": cand["inliers_b"],
    } if return_viz_payload else None
    return res, payload
