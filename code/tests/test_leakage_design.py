import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from matching.leakage_design import build_design


class TestDesign(unittest.TestCase):
    def setUp(self) -> None:
        self.family = np.repeat(np.arange(80), 6)
        self.label = (self.family % 2).astype(int)
        self.links = np.array([(6 * f + a, 6 * f + b) for f in range(80) for a in range(6) for b in range(a + 1, 6)])
        self.d = build_design(self.family, self.label, self.links, 3)

    def test_blocks_have_equal_size_and_class_mix(self) -> None:
        ref = np.bincount(self.label[self.d.block("C0_unrelated")])
        for c in ("C1_exact", "C2_transformed", "C4_mixed"):
            b = self.d.block(c)
            self.assertEqual(len(set(b)), len(b))
            np.testing.assert_array_equal(np.bincount(self.label[b]), ref)

    def test_control_has_no_family_contact_with_test(self) -> None:
        clean = np.r_[self.d.base, self.d.val, self.d.unrelated]
        self.assertFalse(set(self.family[clean]) & set(self.family[self.d.test]))
        self.assertFalse(set(self.family[self.d.base]) & set(self.family[self.d.val]))

    def test_transformed_block_is_linked_but_not_the_test_image(self) -> None:
        known = set(map(tuple, np.sort(self.links, 1)))
        for t, s in zip(self.d.test, self.d.transformed):
            self.assertIn((min(t, s), max(t, s)), known)
        self.assertFalse(set(self.d.test) & set(self.d.transformed))

    def test_seed_is_repeatable(self) -> None:
        np.testing.assert_array_equal(self.d.test, build_design(self.family, self.label, self.links, 3).test)


if __name__ == "__main__":
    unittest.main()
