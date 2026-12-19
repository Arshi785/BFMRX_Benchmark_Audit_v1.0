import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from matching.families import assign_families, components, crossing_edges, link_reason
from matching.ncc64 import max_pose_ncc, pose_vectors


def _image(seed: int, shape: tuple[int, int] = (90, 130)) -> np.ndarray:
    from PIL import Image

    small = np.random.default_rng(seed).integers(0, 255, (6, 8), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize(shape[::-1], Image.Resampling.BICUBIC))


class TestNcc(unittest.TestCase):
    def test_rotated_mirrored_copy_matches_both_directions(self) -> None:
        a = _image(1)
        b = np.ascontiguousarray(np.rot90(np.fliplr(a)))
        pa, pb = pose_vectors(a)[None], pose_vectors(b)[None]
        self.assertGreater(max_pose_ncc(pa, pb)[0, 0], 0.98)
        self.assertGreater(max_pose_ncc(pb, pa)[0, 0], 0.98)

    def test_brightness_change_matches_and_other_image_does_not(self) -> None:
        a = _image(1)
        dim = (a * 0.6 + 20).astype(np.uint8)
        self.assertGreater(max_pose_ncc(pose_vectors(a)[None], pose_vectors(dim)[None])[0, 0], 0.98)
        self.assertLess(max_pose_ncc(pose_vectors(a)[None], pose_vectors(_image(2))[None])[0, 0], 0.98)

    def test_flat_image_never_matches(self) -> None:
        flat = pose_vectors(np.zeros((50, 50), np.uint8))[None]
        self.assertEqual(max_pose_ncc(flat, flat)[0, 0], 0.0)


class TestFamilies(unittest.TestCase):
    def test_filename_alone_does_not_link(self) -> None:
        self.assertEqual(link_reason("UNRESOLVED", 0.5, True, 5, 2, 0.9), "")
        self.assertEqual(link_reason("UNRESOLVED", 0.5, True, 14, 5, 0.7), "lineage_plus_sift")
        self.assertEqual(link_reason("UNRESOLVED", 0.5, False, 14, 5, 0.7), "")
        self.assertEqual(link_reason("UNRESOLVED", 0.985, False, 0, 0, 0.0), "ncc64")

    def test_components_are_transitive(self) -> None:
        lab = components(5, [(0, 1), (1, 2)])
        self.assertEqual(lab[0], lab[2])
        self.assertEqual(len(set(lab)), 3)

    def test_assignment_meets_quotas_without_splitting_families(self) -> None:
        counts = np.array([[5, 0], [3, 0], [2, 0], [0, 4], [0, 4], [1, 2]])
        quotas = np.array([[6, 6], [5, 4]])
        part, _, _ = assign_families(counts, quotas)
        for s in range(2):
            np.testing.assert_array_equal(counts[part == s].sum(0), quotas[s])

    def test_crossing_edges(self) -> None:
        self.assertEqual(crossing_edges([(0, 1), (1, 2)], np.array(["a", "a", "b"])), 1)


if __name__ == "__main__":
    unittest.main()
