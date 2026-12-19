"""
Corrected Dihedral D4 Perceptual Difference Hashing (dHash).

Key invariants enforced:
1. Exact 8-pose D4 group transformations computed on native luminance arrays via
   `np.rot90` and `np.fliplr` (zero clipping for rectangular H != W images).
2. 9 x 8 bilinear resampling (`Image.Resampling.BILINEAR`) and strict left > right
   comparison across 8 rows x 8 column pairs = 64 bits.
3. Explicit unsigned 64-bit MSB-first packing (`uint64`):
   - row 0, col 0 occupies bit 63 (MSB)
   - row 7, col 7 occupies bit 0  (LSB)
4. Pairwise distances evaluated strictly via pose-minimum Hamming distances
   (both `sym_1x8` and `full_8x8`), never via invalid canonical orbit-min XOR.
"""

from __future__ import annotations

from typing import List

import numpy as np
from PIL import Image

POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(arr: np.ndarray | int | np.uint64) -> np.ndarray:
    """Vectorized population count on unsigned 64-bit integer arrays."""
    u = np.asarray(arr, dtype=np.uint64)
    scalar = u.ndim == 0
    if scalar:
        u = u.reshape(1)
    byte_view = np.ascontiguousarray(u).view(np.uint8).reshape(u.shape + (8,))
    out = POPCOUNT_LUT[byte_view].sum(axis=-1, dtype=np.int32)
    return int(out[0]) if scalar else out


def compute_dhash64_msb(luminance_u8: np.ndarray) -> np.uint64:
    """
    Compute 64-bit MSB-first horizontal difference hash from a 2D uint8 luminance array.
    """
    if luminance_u8.ndim != 2 or luminance_u8.dtype != np.uint8:
        raise ValueError("Expected 2D uint8 luminance array.")
    small = Image.fromarray(luminance_u8).resize(
        (9, 8), Image.Resampling.BILINEAR
    )
    pixels = np.asarray(small, dtype=np.uint8)  # shape (8, 9)
    bits = (pixels[:, :-1] > pixels[:, 1:]).reshape(-1)  # 64 booleans, row-major
    val = np.uint64(0)
    one = np.uint64(1)
    for b in bits:
        val = (val << one) | np.uint64(int(b))
    return val


def generate_d4_poses(luminance_u8: np.ndarray) -> List[np.ndarray]:
    """
    Generate all 8 orthogonal poses in the dihedral group D4 without cropping/clipping
    arbitrary rectangular H x W shapes:
      poses 0..3: k * 90 deg CCW rotations (k=0,1,2,3) of unflipped image
      poses 4..7: k * 90 deg CCW rotations (k=0,1,2,3) of horizontally mirrored image
    Note: pose 0 is always the exact original orientation (`np.ascontiguousarray(luminance_u8)`).
    """
    if luminance_u8.ndim != 2 or luminance_u8.dtype != np.uint8:
        raise ValueError("Expected 2D uint8 luminance array.")
    poses: List[np.ndarray] = []
    for base in (luminance_u8, np.fliplr(luminance_u8)):
        for k in range(4):
            p = np.rot90(base, k) if k > 0 else base
            poses.append(np.ascontiguousarray(p))
    return poses


def compute_d4_pose_hashes(luminance_u8: np.ndarray) -> np.ndarray:
    """Return `(8,) np.uint64` array of MSB dHashes across all 8 D4 poses (pose 0 = identity)."""
    return np.array(
        [compute_dhash64_msb(p) for p in generate_d4_poses(luminance_u8)],
        dtype=np.uint64,
    )


def pairwise_sym_1x8_distance(poses_a: np.ndarray, poses_b: np.ndarray) -> np.ndarray:
    """
    Symmetric 1x8 pose-minimum distance:
      d_sym(A, B) = min( min_g H(pose0(A), pose_g(B)), min_g H(pose_g(A), pose0(B)) )
    Accepts poses_a `(N, 8)`, poses_b `(M, 8)` uint64; returns `(N, M)` int32.
    """
    a = np.asarray(poses_a, dtype=np.uint64)
    b = np.asarray(poses_b, dtype=np.uint64)
    if a.ndim == 1 and b.ndim == 1:
        d_ab = int(popcount64(a[0] ^ b).min())
        d_ba = int(popcount64(a ^ b[0]).min())
        return min(d_ab, d_ba)
    d_ab = popcount64(a[:, 0][:, None, None] ^ b[None, :, :]).min(axis=2)
    d_ba = popcount64(a[:, None, :] ^ b[:, 0][None, :, None]).min(axis=2)
    return np.minimum(d_ab, d_ba)


def pairwise_full_8x8_distance(poses_a: np.ndarray, poses_b: np.ndarray) -> np.ndarray:
    """
    Full 8x8 D4 pose-minimum distance:
      d_8x8(A, B) = min_{g1, g2 in D4} H(pose_{g1}(A), pose_{g2}(B))
    Handles minor non-equivariance caused by 9x8 bilinear resampling (9 != 8)
    and guarantees exact invariance when either input image is rotated/flipped.
    Accepts poses_a `(N, 8)`, poses_b `(M, 8)` uint64 (or 1D pairs); returns `(N, M)` int32.
    """
    a = np.asarray(poses_a, dtype=np.uint64)
    b = np.asarray(poses_b, dtype=np.uint64)
    if a.ndim == 1 and b.ndim == 1:
        return int(popcount64(a[:, None] ^ b[None, :]).min())
    return popcount64(a[:, None, :, None] ^ b[None, :, None, :]).min(axis=(2, 3))


def canonical_orbit_min_distance(poses_a: np.ndarray, poses_b: np.ndarray) -> np.ndarray:
    """
    DEPRECATED / FAULTY comparison retained solely for forensic audit & regression tests.
    Computes H(min(poses_a), min(poses_b)) which is NOT equal to min_g H(a, g*b).
    """
    a = np.asarray(poses_a, dtype=np.uint64)
    b = np.asarray(poses_b, dtype=np.uint64)
    if a.ndim == 1 and b.ndim == 1:
        return int(popcount64(np.uint64(a.min()) ^ np.uint64(b.min())))
    return popcount64(a.min(axis=1)[:, None] ^ b.min(axis=1)[None, :])
