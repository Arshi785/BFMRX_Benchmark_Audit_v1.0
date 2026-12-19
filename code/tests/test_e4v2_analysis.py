import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from e4v2_analyze import analyze, compare


class TestAnalysis(unittest.TestCase):
    def test_no_effect_is_not_significant(self) -> None:
        d = np.r_[np.ones(20), -np.ones(20), np.zeros(80)]
        gap, lo, hi, p = compare(d, np.random.default_rng(0))
        self.assertEqual(gap, 0)
        self.assertTrue(lo < 0 < hi and p > 0.5)

    def test_family_is_the_unit(self) -> None:
        one = pd.DataFrame([{"family": f, "condition": c, "label": 1, "alteration": "clear", "p_last": float(c != "unrelated" or f % 2), "p_best": 1.0}
                            for f in range(40) for c in ("unrelated", "exact", "altered")])
        a, b = analyze(one), analyze(pd.concat([one] * 6))
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(a.difference[0], 50)
        self.assertTrue((a.p_holm.dropna() >= a.p[a.p_holm.notna()]).all())


if __name__ == "__main__":
    unittest.main()
