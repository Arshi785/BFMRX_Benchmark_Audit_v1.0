"""BFMRX_Leakage_Revision_v2 matching package (read-only audit utilities)."""

from .decoding import DecodeRecord, decode_image_with_diagnostics, luminance_bt601_floor
from .dhash import (
    canonical_orbit_min_distance,
    compute_d4_pose_hashes,
    compute_dhash64_msb,
    generate_d4_poses,
    pairwise_full_8x8_distance,
    pairwise_sym_1x8_distance,
    popcount64,
)
from .correlation import (
    aspect_ratio_min_diff,
    batch_max_d4_corr,
    compute_thumbnail32,
    max_d4_pearson_corr,
)
from .lineage import (
    classify_stem_risk,
    normalize_stem_v1,
    normalize_stem_v2,
)
from .geometric import GeometricResult, classify_evidence_tier, verify_image_pair

__all__ = [
    "DecodeRecord",
    "decode_image_with_diagnostics",
    "luminance_bt601_floor",
    "compute_dhash64_msb",
    "generate_d4_poses",
    "compute_d4_pose_hashes",
    "popcount64",
    "pairwise_sym_1x8_distance",
    "pairwise_full_8x8_distance",
    "canonical_orbit_min_distance",
    "compute_thumbnail32",
    "max_d4_pearson_corr",
    "batch_max_d4_corr",
    "aspect_ratio_min_diff",
    "normalize_stem_v1",
    "normalize_stem_v2",
    "classify_stem_risk",
    "GeometricResult",
    "verify_image_pair",
    "classify_evidence_tier",
]
