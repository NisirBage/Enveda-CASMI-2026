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

    def test_pubchem_rows_and_combine(self):
        from casmi.fragments import fragment_masses
        from casmi.rerank_features import FEATURES, FEATURES_PC, candidate_features, combine_pc, pubchem_rows
        smis = ["CCOC(=O)c1ccccc1", "OC(=O)c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O"]
        rng = np.random.default_rng(2)
        mz = np.sort(rng.uniform(20, 200, 25)); it = rng.uniform(0.01, 1.0, 25)
        spectra = [(mz, it, "positive"), (mz + 0.001, it[::-1], "positive")]
        d = {"train": [("K0", smis[0], 0.4, 3.0)], "coconut": [("F1", smis[1], 0.2, -2.0)]}
        items_b, X11 = candidate_features(d, spectra, fragment_masses, 1.5)
        # the same structure as a PubChem candidate gives the COCONUT row except is_coconut
        ip, R = pubchem_rows([("F1", smis[1], 0.2, 2.0, 1.3), ("F2", smis[2], 0.1, 4.0, 1.1)], spectra, fragment_masses, 1.5)
        self.assertEqual([x[2] for x in ip], ["pubchem", "pubchem"])
        self.assertTrue(np.array_equal(R[0, [0, 2, 3, 4, 5, 6, 7, 8]], X11[1, [0, 2, 3, 4, 5, 6, 7, 8]]))
        self.assertEqual(R[0, 1], 0.0)
        items, X = combine_pc(items_b, X11, ip, R)
        self.assertEqual(X.shape, (4, len(FEATURES_PC)))
        self.assertEqual(X[:, -1].tolist(), [0.0, 0.0, 1.0, 1.0])
        # without PubChem candidates the first 11 columns equal candidate_features exactly
        items0, X0 = combine_pc(items_b, X11, [], np.zeros((0, 9)))
        self.assertTrue(np.array_equal(X0[:, :len(FEATURES)], X11))
        self.assertEqual(len(items0), 2)


if __name__ == "__main__":
    unittest.main()
