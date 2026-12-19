"""
Unit tests for BFMRX_Leakage_Revision_v2 matching engine.
Run via:
  PYTHONPATH=BFMRX_Leakage_Revision_v2 python3 -m unittest discover -s BFMRX_Leakage_Revision_v2/tests -v
"""

import os
import io
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

from matching.correlation import aspect_ratio_min_diff, batch_max_d4_corr, compute_thumbnail32, max_d4_pearson_corr
from matching.decoding import decode_image_with_diagnostics, luminance_bt601_floor
from matching.dhash import (
    canonical_orbit_min_distance,
    compute_d4_pose_hashes,
    compute_dhash64_msb,
    generate_d4_poses,
    pairwise_full_8x8_distance,
    pairwise_sym_1x8_distance,
    popcount64,
)
from matching.lineage import classify_stem_risk, has_augmentation_suffix, normalize_stem_v1, normalize_stem_v2


def _make_asymmetric_rgb(width: int, height: int) -> np.ndarray:
    """Construct a strongly asymmetric RGB synthetic radiograph-like phantom."""
    yy, xx = np.mgrid[0:height, 0:width]
    r = ((255.0 * xx) / max(1, width - 1)).astype(np.uint8)
    g = ((200.0 * yy) / max(1, height - 1)).astype(np.uint8)
    b = np.where(xx > 2 * yy, 230, 25).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=2)
    rgb[: max(2, height // 4), : max(2, width // 3)] = [250, 240, 235]
    rgb[height // 2 :, width // 2 :] = (rgb[height // 2 :, width // 2 :] // 2)
    return rgb


class TestD4MatchingEngine(unittest.TestCase):
    def test_d4_invariance_square_and_rectangular_no_clipping(self):
        for w, h in [(32, 32), (64, 24), (24, 64)]:
            rgb = _make_asymmetric_rgb(w, h)
            lum = luminance_bt601_floor(rgb)
            p_base = compute_d4_pose_hashes(lum)
            poses = generate_d4_poses(lum)
            self.assertEqual(len(poses), 8)
            for idx, pose_lum in enumerate(poses):
                if w != h and (idx % 2 == 1):
                    self.assertEqual(pose_lum.shape, (w, h))  # rotated 90/270 swaps H and W cleanly
                p_trans = compute_d4_pose_hashes(pose_lum)
                self.assertEqual(pairwise_sym_1x8_distance(p_base, p_trans), 0)
                self.assertEqual(pairwise_full_8x8_distance(p_base, p_trans), 0)

    def test_msb_first_bit_packing_exact(self):
        # Strictly decreasing across row 0 (top-left bit 63..56 = 1), increasing elsewhere (0)
        arr = np.zeros((8, 9), dtype=np.uint8)
        arr[0] = np.array([90, 80, 70, 60, 50, 40, 30, 20, 10], dtype=np.uint8)
        # Rows 1..7 equal everywhere -> left > right is False -> 0 bits
        h = compute_dhash64_msb(arr)
        self.assertEqual(int(h), 0xFF00000000000000)
        # Only bit 0 (row 7, col 7 > col 8) set -> 0x0000000000000001
        arr2 = np.zeros((8, 9), dtype=np.uint8)
        arr2[7, 7] = 50
        arr2[7, 8] = 10
        self.assertEqual(int(compute_dhash64_msb(arr2)), 1)

    def test_unsigned_popcount_high_bit(self):
        a = np.uint64(0xFFFFFFFFFFFFFFFF)
        b = np.uint64(0x0000000000000000)
        self.assertEqual(popcount64(a ^ b), 64)
        c = np.uint64(0x8000000000000001)
        self.assertEqual(popcount64(c), 2)
        vec = np.array([a ^ b, c], dtype=np.uint64)
        self.assertEqual(popcount64(vec).tolist(), [64, 2])

    def test_orbit_min_xor_counterexample(self):
        """
        Prove canonical orbit-min XOR != true D4 pose-min Hamming:
        Construct two pose sets where an exact/near match exists at one pose
        (`true_8x8 == 0`), yet unrelated poses achieve distinct numeric minima.
        """
        rng = np.random.default_rng(7)
        found = False
        for _ in range(50):
            a1 = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
            a2 = np.fliplr(np.rot90(a1, 1)).copy()
            a2[0:8, 0:8] ^= 40
            p1 = compute_d4_pose_hashes(a1)
            p2 = compute_d4_pose_hashes(a2)
            if pairwise_full_8x8_distance(p1, p2) == 0 and canonical_orbit_min_distance(p1, p2) >= 20:
                found = True
                break
        self.assertTrue(found)

    def test_bt601_luminance_and_grayscale_identity(self):
        # Verify exact floor arithmetic and grayscale identity
        rgb = np.array([[[100, 150, 200], [255, 255, 255], [42, 42, 42]]], dtype=np.uint8)
        lum = luminance_bt601_floor(rgb)
        self.assertEqual(int(lum[0, 0]), (299 * 100 + 587 * 150 + 114 * 200) // 1000)
        self.assertEqual(int(lum[0, 1]), 255)
        self.assertEqual(int(lum[0, 2]), 42)

    def test_truncated_jpeg_strict_vs_recovery_diagnostics(self):
        # Create an in-memory truncated JPEG inside BytesIO -> verify strict vs recovered via helper on real workspace file if present
        trunc_sample = Path(os.environ.get("BFMRX_IMAGES", "images")) / "train/not fractured/IMG0004134.jpg"
        if not trunc_sample.exists():
            self.skipTest("Raw Kaggle archive not present on disk.")
        rec, lum = decode_image_with_diagnostics(trunc_sample)
        self.assertFalse(rec.strict_decode_ok)
        self.assertEqual(rec.strict_pixel_sha256_bt601, "DECODE_ERROR")
        self.assertTrue(rec.recovered_decode_ok)
        self.assertIsNotNone(lum)
        self.assertEqual((rec.width, rec.height), (373, 454))
        self.assertIn("TRUNCATED_JPEG_RECOVERY", rec.recovery_limitation)
        # Ensure global Pillow state is cleanly restored to strict
        self.assertFalse(ImageFile.LOAD_TRUNCATED_IMAGES)

    def test_supporting_correlation_d4_invariance(self):
        rgb = _make_asymmetric_rgb(48, 36)
        lum = luminance_bt601_floor(rgb)
        t0 = compute_thumbnail32(lum)
        t_rot = compute_thumbnail32(np.ascontiguousarray(np.fliplr(np.rot90(lum, 1))))
        corr = max_d4_pearson_corr(t0, t_rot)
        self.assertGreater(corr, 0.999)
        batch_c = batch_max_d4_corr(t0, np.stack([t0, t_rot], axis=0))
        self.assertTrue(np.all(batch_c > 0.999))
        self.assertAlmostEqual(aspect_ratio_min_diff(48, 36, 36, 48), 0.0, places=6)

    def test_lineage_stem_normalization_and_risk(self):
        self.assertEqual(normalize_stem_v1("10(1).jpg"), "10(1)")
        self.assertEqual(normalize_stem_v2("10(1).jpg"), "10")
        self.assertEqual(normalize_stem_v2("1-rotated1-rotated2 - Copy (1).jpg"), "1")
        self.assertEqual(classify_stem_risk("1"), "generic_numeric")
        self.assertEqual(classify_stem_risk("10(1)"), "generic_numeric_paren")
        self.assertEqual(classify_stem_risk("images3"), "generic_word")
        self.assertEqual(classify_stem_risk("IMG0004134"), "dataset_img_index")
        self.assertEqual(classify_stem_risk("348px-T9-T10_change_fracture_from_MVA"), "specific_identifier")
        self.assertTrue(has_augmentation_suffix("1-rotated1.jpg"))
        self.assertFalse(has_augmentation_suffix("1.png"))

    def test_batch_distance_matrix_parity_and_palette_decoding(self):
        rng = np.random.default_rng(123)
        a = luminance_bt601_floor(_make_asymmetric_rgb(40, 28))
        b = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
        pa = compute_d4_pose_hashes(a)
        pb = compute_d4_pose_hashes(b)
        mat_a = np.stack([pa, pb], axis=0)
        m1 = pairwise_sym_1x8_distance(mat_a, mat_a)
        m8 = pairwise_full_8x8_distance(mat_a, mat_a)
        self.assertEqual(m1.shape, (2, 2))
        self.assertEqual(m8.shape, (2, 2))
        self.assertEqual(int(m1[0, 0]), 0)
        self.assertEqual(int(m8[0, 1]), pairwise_full_8x8_distance(pa, pb))
        self.assertEqual(int(m1[0, 1]), int(m1[1, 0]))
        self.assertEqual(int(m8[0, 1]), int(m8[1, 0]))

        # Palette PNG with transparency in real workspace if available
        p_sample = Path(os.environ.get("BFMRX_IMAGES", "images")) / "train/fractured/Pre-operative-radiograph-of-a-pathological-fracture-involving-the-proximal-humerus-The.png"
        if p_sample.exists():
            rec, lum = decode_image_with_diagnostics(p_sample)
            self.assertTrue(rec.strict_decode_ok)
            self.assertTrue(rec.has_transparency)
            self.assertIsNotNone(lum)
            self.assertIn("ALPHA_TRANSPARENCY", rec.recovery_limitation)

    def test_zero_variance_uniform_image_correlation_and_dhash_safe(self):
        flat = np.full((32, 32), 128, dtype=np.uint8)
        t_flat = compute_thumbnail32(flat)
        t_other = compute_thumbnail32(luminance_bt601_floor(_make_asymmetric_rgb(32, 32)))
        self.assertEqual(max_d4_pearson_corr(t_flat, t_other), 0.0)
        self.assertTrue(np.all(compute_d4_pose_hashes(flat) == 0))
        empty_b = np.empty((0, 32, 32), dtype=np.float32)
        self.assertEqual(len(batch_max_d4_corr(t_other, empty_b)), 0)


if __name__ == "__main__":
    unittest.main()
