"""Spectral curation and similarity tests."""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from casmi.spectra import clean_spectrum, cosine, entropy_similarity, entropy_weight  # noqa: E402


def spec(mz, it):
    return np.array(mz, np.float32), np.array(it, np.float32)


class TestClean(unittest.TestCase):
    def test_precursor_region_floor_topn(self):
        mz, it = clean_spectrum([50, 60, 70, 199.5, 250], [0.005, 1.0, 0.5, 0.9, 0.3], 200.0, max_peaks=2)
        self.assertEqual(mz.tolist(), [60.0, 70.0])  # 50 below floor, 199.5 in precursor region, 250 above
        self.assertAlmostEqual(float(it.max()), 1.0)

    def test_empty(self):
        mz, it = clean_spectrum([], [], 100.0)
        self.assertEqual(mz.size, 0)


class TestSimilarity(unittest.TestCase):
    A = spec([50.0, 75.0, 100.0], [1.0, 0.5, 0.2])
    B = spec([50.005, 80.0, 100.002], [0.9, 0.4, 0.3])

    def test_identical_is_one(self):
        w = entropy_weight(self.A[1])
        self.assertAlmostEqual(entropy_similarity(self.A[0], w, self.A[0], w), 1.0, places=6)
        self.assertAlmostEqual(cosine(*self.A, *self.A), 1.0, places=6)

    def test_disjoint_is_zero(self):
        C = spec([300.0, 310.0], [1.0, 1.0])
        self.assertEqual(cosine(*self.A, *C), 0.0)
        self.assertEqual(entropy_similarity(self.A[0], entropy_weight(self.A[1]), C[0], entropy_weight(C[1])), 0.0)

    def test_symmetric_and_bounded(self):
        wa, wb = entropy_weight(self.A[1]), entropy_weight(self.B[1])
        s1 = entropy_similarity(self.A[0], wa, self.B[0], wb)
        s2 = entropy_similarity(self.B[0], wb, self.A[0], wa)
        self.assertAlmostEqual(s1, s2, places=6)
        self.assertTrue(0 < s1 < 1)
        self.assertAlmostEqual(cosine(*self.A, *self.B), cosine(*self.B, *self.A), places=6)

    def test_tolerance(self):
        self.assertEqual(cosine(*self.A, *spec([50.02], [1.0]), tol=0.01), 0.0)
        self.assertGreater(cosine(*self.A, *spec([50.02], [1.0]), tol=0.05), 0.0)

    def test_one_to_one_matching(self):
        # two query peaks within tolerance of one reference peak: only one may match
        a = spec([100.000, 100.004], [1.0, 1.0])
        b = spec([100.002], [1.0])
        self.assertAlmostEqual(cosine(*a, *b), 1 / math.sqrt(2), places=5)


if __name__ == "__main__":
    unittest.main()
