"""
Supporting Visual Pixel-Correlation & Geometry Diagnostics.

IMPORTANT METHODOLOGICAL STATUS:
Zero-mean normalized D4-aligned Pearson correlation (`max_d4_pearson_corr`) and
aspect-ratio matching are implemented strictly as **supporting diagnostic signals**
alongside perceptual dHash. They must NOT be presented as an independently
validated duplicate threshold prior to blinded manual annotation (Step 3).
"""

from __future__ import annotations

from typing import List

import numpy as np
from PIL import Image


def compute_thumbnail32(luminance_u8: np.ndarray) -> np.ndarray:
    """Downsample 2D uint8 luminance map to normalized 32 x 32 float32 array."""
    small = Image.fromarray(luminance_u8).resize(
        (32, 32), Image.Resampling.BILINEAR
    )
    return np.asarray(small, dtype=np.float32)


def _d4_unit_vectors(thumb32: np.ndarray) -> np.ndarray:
    """Return `(8, 1024)` L2-normalized zero-mean pose vectors across D4."""
    vecs: List[np.ndarray] = []
    for base in (thumb32, np.fliplr(thumb32)):
        for k in range(4):
            t = np.rot90(base, k) if k > 0 else base
            v = t.reshape(-1).astype(np.float32)
            v = v - v.mean()
            norm = float(np.linalg.norm(v))
            vecs.append(v / norm if norm > 1e-8 else np.zeros_like(v))
    return np.vstack(vecs)


def max_d4_pearson_corr(thumb_a: np.ndarray, thumb_b: np.ndarray) -> float:
    """Maximum Pearson correlation across all 8 dihedral D4 poses on 32x32 thumbnails."""
    va = thumb_a.reshape(-1).astype(np.float64)
    va = va - va.mean()
    na = float(np.linalg.norm(va))
    if na <= 1e-8:
        return 0.0
    ua = va / na
    ub8 = _d4_unit_vectors(thumb_b).astype(np.float64)  # (8, 1024)
    return float(np.max(np.einsum("kj,j->k", ub8, ua)))


def batch_max_d4_corr(
    thumb_a: np.ndarray,
    thumbs_b: np.ndarray,
) -> np.ndarray:
    """
    Vectorized D4-aligned Pearson correlation between one `(32, 32)` thumbnail A and
    `(M, 32, 32)` thumbnails B -> returns `(M,)` float32 correlations.
    """
    if len(thumbs_b) == 0:
        return np.empty(0, dtype=np.float32)
    ua8 = _d4_unit_vectors(thumb_a).astype(np.float64)  # (8, 1024)
    vb = thumbs_b.reshape(len(thumbs_b), -1).astype(np.float64)
    vb = vb - vb.mean(axis=1, keepdims=True)
    nb = np.linalg.norm(vb, axis=1, keepdims=True)
    ub = np.divide(vb, np.where(nb > 1e-12, nb, 1.0))
    return np.einsum("ij,kj->ik", ub, ua8).max(axis=1).astype(np.float32)


def aspect_ratio_min_diff(w1: int, h1: int, w2: int, h2: int) -> float:
    """
    Minimum absolute difference in aspect ratio allowing 90-deg portrait/landscape swap:
      min(|w1/h1 - w2/h2|, |w1/h1 - h2/w2|)
    """
    if min(w1, h1, w2, h2) <= 0:
        return float("inf")
    r1 = w1 / h1
    r2 = w2 / h2
    return float(min(abs(r1 - r2), abs(r1 - (1.0 / r2))))
