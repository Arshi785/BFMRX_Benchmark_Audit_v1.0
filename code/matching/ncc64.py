"""Zero-mean normalized cross-correlation on 64x64 grayscale thumbnails.

Criterion from Vangala et al., arXiv:2610.00421 (duplicate when rho >= 0.98),
extended here to the best of the 8 D4 poses.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .dhash import generate_d4_poses

SIZE = 64
DUPLICATE_RHO = 0.98


def unit_vector(luminance_u8: np.ndarray) -> np.ndarray:
    """Resize to 64x64, mean-center and scale to unit length (zeros for a flat image)."""
    img = Image.fromarray(luminance_u8).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    vec = np.asarray(img, dtype=np.float32).ravel()
    vec = vec - vec.mean()
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else np.zeros_like(vec)


def pose_vectors(luminance_u8: np.ndarray) -> np.ndarray:
    """Return (8, 4096) unit vectors, one per D4 pose; pose 0 is the original."""
    return np.stack([unit_vector(p) for p in generate_d4_poses(luminance_u8)])


def max_pose_ncc(poses_a: np.ndarray, poses_b: np.ndarray) -> np.ndarray:
    """(N, 8, D) and (M, 8, D) -> (N, M) best correlation over relative D4 poses."""
    identity_b = poses_b[:, 0].T
    # Apple Accelerate raises spurious floating-point flags in matmul; the result is checked below.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        best = poses_a[:, 0] @ identity_b
        for pose in range(1, poses_a.shape[1]):
            np.maximum(best, poses_a[:, pose] @ identity_b, out=best)
    if not np.isfinite(best).all():
        raise FloatingPointError("Non-finite correlation.")
    return np.clip(best, -1.0, 1.0)
