"""Unit tests for the 3-level mathematical & geometric verification module."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from matching.geometric import _candidate_rank, verify_image_pair


def _make_synthetic_radiograph(w: int = 256, h: int = 320, seed: int = 7) -> np.ndarray:
    """Create a synthetic textured bone-like radiograph with rich multi-scale features."""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Bone shaft & cortex structure (off-center asymmetric landmarks)
    cx = 0.48 * w + 12.0 * np.sin(yy / 45.0)
    shaft = np.exp(-((xx - cx) ** 2) / (2.0 * (0.14 * w) ** 2))
    cortex_l = np.exp(-((xx - (cx - 0.13 * w)) ** 2) / 14.0)
    cortex_r = np.exp(-((xx - (cx + 0.13 * w)) ** 2) / 14.0)
    epiphysis = np.exp(-(((yy - 0.72 * h) ** 2) / (2.0 * 32.0 ** 2) + ((xx - cx) ** 2) / (2.0 * 44.0 ** 2)))

    # Smooth trabecular-like multi-frequency sinusoidal + filtered speckle texture
    noise = cv2.GaussianBlur(rng.normal(0.0, 28.0, size=(h, w)).astype(np.float32), (0, 0), 2.2)
    fine = cv2.GaussianBlur(rng.normal(0.0, 18.0, size=(h, w)).astype(np.float32), (0, 0), 1.0)
    trabeculae = (shaft + 0.8 * epiphysis) * (85.0 + noise + 0.6 * fine + 18.0 * np.sin(xx / 4.5 + yy / 6.0))
    canvas += 15.0 + trabeculae + 55.0 * cortex_l + 48.0 * cortex_r

    # Distinct anatomical notch / fiducial markers breaking bilateral symmetry
    cv2.circle(canvas, (int(0.28 * w), int(0.22 * h)), 9, 210.0, 2)
    cv2.line(canvas, (int(0.55 * w), int(0.68 * h)), (int(0.68 * w), int(0.61 * h)), 230.0, 3)
    cv2.putText(canvas, "R42", (int(0.14 * w), int(0.18 * h)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 225.0, 2)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def _make_forearm_radiograph(w: int = 256, h: int = 256, seed: int = 202) -> np.ndarray:
    """Create a clearly distinct two-bone forearm-like phantom for negative tests."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    radius = np.exp(-((xx - (0.34 * w - 6.0 * np.cos(yy / 35.0))) ** 2) / 140.0)
    ulna = np.exp(-((xx - (0.64 * w + 5.0 * np.cos(yy / 40.0))) ** 2) / 110.0)
    tex = cv2.GaussianBlur(rng.normal(0.0, 26.0, size=(h, w)).astype(np.float32), (0, 0), 1.8)
    b_f = 18.0 + (radius + ulna) * (90.0 + tex + 20.0 * np.cos(xx / 3.8 - yy / 5.2))
    cv2.ellipse(b_f, (110, 48), (22, 14), 15, 0, 360, 175.0, 2)
    cv2.ellipse(b_f, (152, 52), (18, 12), -20, 0, 360, 165.0, 2)
    cv2.putText(b_f, "L17", (190, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 230.0, 2)
    return np.clip(b_f, 0, 255).astype(np.uint8)


class TestGeometricVerification(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _save_png(self, arr: np.ndarray, name: str) -> Path:
        p = self.root / name
        Image.fromarray(arr).convert("RGB").save(p, format="PNG")
        return p

    def test_level1_exact_pixel_different_file_bytes(self):
        arr = _make_synthetic_radiograph(240, 300, seed=11)
        p1 = self._save_png(arr, "a.png")
        p2 = self.root / "b.bmp"
        Image.fromarray(arr).convert("RGB").save(p2, format="BMP")
        res, _ = verify_image_pair(p1, p2)
        self.assertTrue(res.strict_decode_both_ok)
        self.assertFalse(res.same_md5)
        self.assertTrue(res.same_strict_pixel_bt601)
        self.assertEqual(res.evidence_tier, "CONFIRMED_IDENTITY")
        self.assertEqual(res.reg_ncc, 1.0)
        self.assertEqual(res.reg_ssim, 1.0)

    def test_rotation_scale_crop_contrast_shift_verified_candidate(self):
        arr = _make_synthetic_radiograph(300, 360, seed=21)
        h, w = arr.shape
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 22.5, 0.85)
        M[0, 2] -= 10.0
        M[1, 2] += 14.0
        warped = cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        # Apply linear contrast/brightness perturbation + slight JPEG compression
        aug = np.clip(warped.astype(np.float32) * 0.88 + 12.0, 0, 255).astype(np.uint8)
        p1 = self._save_png(arr, "orig.png")
        p2 = self.root / "rot_aug.jpg"
        Image.fromarray(aug).convert("RGB").save(p2, format="JPEG", quality=88)

        res, _ = verify_image_pair(p1, p2)
        self.assertEqual(res.evidence_tier, "VERIFIED_CANDIDATE")
        self.assertFalse(res.reflected)
        self.assertGreaterEqual(res.n_inliers, 20)
        self.assertGreaterEqual(res.inlier_grid_cells_4x4, 4)
        self.assertGreaterEqual(res.reg_ncc, 0.92)
        self.assertGreaterEqual(res.reg_ssim, 0.70)
        self.assertAlmostEqual(abs(res.rotation_deg), 22.5, delta=3.0)

    def test_horizontal_reflection_plus_rotation_caught(self):
        arr = _make_synthetic_radiograph(280, 320, seed=31)
        h, w = arr.shape
        mirrored = np.fliplr(arr)
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), -17.0, 1.0)
        aug = cv2.warpAffine(mirrored, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        p1 = self._save_png(arr, "a_ref.png")
        p2 = self._save_png(aug, "b_mir_rot.png")

        res, _ = verify_image_pair(p1, p2)
        self.assertEqual(res.evidence_tier, "VERIFIED_CANDIDATE")
        self.assertTrue(res.reflected)
        self.assertGreaterEqual(res.n_inliers, 20)
        self.assertGreaterEqual(res.reg_ncc, 0.92)
        self.assertGreaterEqual(res.reg_ssim, 0.75)

    def test_aspect_squashed_224x224_vs_tall_original_caught(self):
        tall = _make_synthetic_radiograph(320, 640, seed=41)
        squashed = cv2.resize(tall, (224, 224), interpolation=cv2.INTER_AREA)
        # Rotate after squashing (simulating Kaggle augmentation order)
        M = cv2.getRotationMatrix2D((112.0, 112.0), 12.0, 1.0)
        sq_rot = cv2.warpAffine(squashed, M, (224, 224), flags=cv2.INTER_LINEAR, borderValue=0)
        p1 = self._save_png(sq_rot, "sq_rot.png")
        p2 = self._save_png(tall, "tall.png")

        res, _ = verify_image_pair(p1, p2)
        self.assertEqual(res.evidence_tier, "VERIFIED_CANDIDATE")
        self.assertEqual(res.transform_mode, "aspect_normalized_similarity")
        self.assertGreaterEqual(res.n_inliers, 20)
        self.assertGreaterEqual(res.reg_ncc, 0.88)
        self.assertGreaterEqual(res.reg_ssim, 0.70)

    def test_distinct_anatomies_not_falsely_verified(self):
        a = _make_synthetic_radiograph(256, 256, seed=101)
        b = _make_forearm_radiograph(256, 256, seed=202)
        p1 = self._save_png(a, "dist_a.png")
        p2 = self._save_png(b, "dist_b.png")

        res, _ = verify_image_pair(p1, p2, d_full_8x8=14, supporting_d4_corr=0.45)
        self.assertNotIn(res.evidence_tier, ("CONFIRMED_IDENTITY", "VERIFIED_CANDIDATE"))
        self.assertEqual(res.evidence_tier, "UNCERTAIN_LOW_CORRESPONDENCE")

    def test_localized_marker_decoy_marked_unresolved_not_verified(self):
        a = _make_synthetic_radiograph(256, 256, seed=303)
        b = _make_forearm_radiograph(256, 256, seed=404)
        # Plant identical small corner stamp on unrelated bones -> SIFT matches only tiny corner!
        stamp = np.zeros((44, 44), dtype=np.uint8)
        cv2.putText(stamp, "XY9", (3, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 240, 2)
        cv2.circle(stamp, (22, 22), 18, 220, 1)
        a[10:54, 10:54] = stamp
        b[10:54, 10:54] = stamp
        p1 = self._save_png(a, "decoy_a.png")
        p2 = self._save_png(b, "decoy_b.png")

        res, _ = verify_image_pair(p1, p2, d_full_8x8=12, supporting_d4_corr=0.40)
        self.assertNotEqual(res.evidence_tier, "VERIFIED_CANDIDATE")

    def test_candidate_rank_prefers_distributed_over_clustered_decoy(self):
        clustered_decoy = {
            "inlier_grid_cells_4x4": 3,
            "inlier_hull_area_frac": 0.02,
            "overlap_min_frac": 0.90,
            "n_inliers": 18,
            "inlier_interior_frac": 1.0,
            "reg_ncc": 0.58,
        }
        distributed_valid = {
            "inlier_grid_cells_4x4": 4,
            "inlier_hull_area_frac": 0.11,
            "overlap_min_frac": 0.89,
            "n_inliers": 12,
            "inlier_interior_frac": 1.0,
            "reg_ncc": 0.91,
        }
        self.assertGreater(_candidate_rank(distributed_valid), _candidate_rank(clustered_decoy))


if __name__ == "__main__":
    unittest.main()
