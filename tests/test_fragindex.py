"""The fragment index must agree with the pairwise entropy similarity when matches are one-to-one."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from casmi.fragindex import FragmentIndex  # noqa: E402
from casmi.spectra import entropy_similarity, entropy_weight  # noqa: E402


class TestFragmentIndex(unittest.TestCase):
    def test_matches_pairwise(self):
        rng = np.random.default_rng(0)
        refs = []
        for _ in range(30):
            mz = np.sort(rng.choice(np.arange(50, 500, 0.5), size=15, replace=False)).astype(np.float32)
            refs.append((mz, entropy_weight(rng.random(15).astype(np.float32) + 0.01).astype(np.float32)))
        idx = FragmentIndex(refs, np.arange(30))
        q_mz, q_w = refs[3][0].copy(), refs[3][1].copy()
        q_mz[:5] = refs[7][0][:5] + 0.003  # share some peaks with spectrum 7 too
        q_mz = np.sort(q_mz)
        s = idx.search(q_mz, q_w, tol=0.01)
        for j in range(30):
            expect = entropy_similarity(q_mz, q_w.astype(np.float64), refs[j][0], refs[j][1].astype(np.float64), 0.01)
            self.assertAlmostEqual(float(s[j]), expect, places=4, msg=j)

    def test_self_is_one(self):
        mz = np.array([100.0, 150.0, 200.0], np.float32)
        w = entropy_weight(np.array([1.0, 0.5, 0.2], np.float32)).astype(np.float32)
        idx = FragmentIndex([(mz, w)], np.array([0]))
        self.assertAlmostEqual(float(idx.search(mz, w)[0]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
