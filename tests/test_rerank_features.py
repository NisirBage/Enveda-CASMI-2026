"""exp18 features and pairwise logistic reranker."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


class TestRerankFeatures(unittest.TestCase):
    def test_f_sqrt_equals_explanation_score(self):
        from casmi.fragments import explanation_score, fragment_masses
        from casmi.rerank_features import spectrum_features
        fr = fragment_masses("CCOC(=O)c1ccccc1")
        rng = np.random.default_rng(0)
        mz = np.sort(rng.uniform(20, 160, 30))
        mz[:3] = [105.0335, 77.0386, 51.0230]
        it = rng.uniform(0.01, 1.0, 30)
        for mode in ("positive", "negative"):
            f = spectrum_features(mz, it, fr, mode)
            self.assertAlmostEqual(f[0], explanation_score(mz, it, fr, mode), places=15)
            self.assertTrue(all(0.0 <= x <= 1.0 for x in f))
        self.assertEqual(spectrum_features(np.array([]), np.array([]), fr, "positive"), (0.0,) * 5)

    def test_pairwise_logistic_learns_the_signal(self):
        from casmi.rerank_features import PairwiseLogistic
        rng = np.random.default_rng(1)
        queries = []
        for _ in range(200):
            X = rng.normal(size=(20, 3))
            p = int(np.argmax(X[:, 1] + 0.1 * rng.normal(size=20)))
            queries.append((X, p))
        m = PairwiseLogistic(1.0).fit(queries)
        self.assertGreater(m.w[1], 5 * abs(m.w[0]))
        self.assertGreater(m.w[1], 5 * abs(m.w[2]))
        m2 = PairwiseLogistic.from_dict(m.to_dict())
        self.assertTrue(np.allclose(m2.score(queries[0][0]), m.score(queries[0][0])))


if __name__ == "__main__":
    unittest.main()
