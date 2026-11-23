"""sub005 reranker (casmi.fragrank): asset round-trip, missing-candidate error, LIN rule equals a direct computation, b = 0 equals merge."""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


class TestFragRank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from casmi.fragments import fragment_masses
        cls.smiles = ["CCOC(=O)c1ccccc1", "COC(=O)c1ccccc1C", "OCCc1ccccc1"]
        cls.frags = [fragment_masses(s) for s in cls.smiles]
        cls.d = tempfile.mkdtemp()
        starts, flat, t = [], [], 0
        for f in cls.frags:
            starts.append(t)
            t += len(f)
            flat.append(np.rint(f * 1e5).astype(np.int32))
        pq.write_table(pa.table({"smiles": cls.smiles, "start": pa.array(np.array(starts, np.int64)),
                                 "n": pa.array(np.array([len(f) for f in cls.frags], np.int32))}), os.path.join(cls.d, "frag_index.parquet"))
        pq.write_table(pa.table({"mass_e5": pa.array(np.concatenate(flat))}), os.path.join(cls.d, "frag_masses.parquet"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, ignore_errors=True)

    def test_round_trip_and_missing(self):
        from casmi.fragrank import FragmentAsset
        A = FragmentAsset(self.d)
        for s, f in zip(self.smiles, self.frags):
            self.assertTrue(np.array_equal(A.masses(s), f))
        with self.assertRaises(KeyError):
            A.masses("CCCC")

    def test_lin_rule(self):
        from casmi.fragments import explanation_score
        from casmi.fragrank import FragmentAsset, rerank_lin
        from casmi.pipeline2 import merge
        A = FragmentAsset(self.d)
        scored = {"m": {"train": [("K1", self.smiles[0], 0.30, 1.0)], "coconut": [("F2", self.smiles[1], 0.25, 2.0), ("F3", self.smiles[2], 0.24, 0.5)],
                        "pad": [("P1", "C"), ("P2", "CC")]}}
        spectra = {"m": [(np.array([105.0335, 77.0386]), np.array([1.0, 0.5]), "positive")]}
        self.assertEqual(rerank_lin(scored, spectra, A, 1.5, 0.0), merge(scored, 1.5))
        out = rerank_lin(scored, spectra, A, 1.5, 0.5)["m"]
        base = {"K1": 0.30, "F2": 1.5 * 0.25, "F3": 1.5 * 0.24}
        smi = {"K1": self.smiles[0], "F2": self.smiles[1], "F3": self.smiles[2]}
        comb = {k: base[k] + 0.5 * explanation_score(spectra["m"][0][0], spectra["m"][0][1], A.masses(smi[k]), "positive") for k in base}
        expect = sorted(comb, key=lambda k: -comb[k])
        self.assertEqual([x[1] for x in out[:3]], expect)
        self.assertEqual([x[1] for x in out[3:]], ["P1", "P2"])


if __name__ == "__main__":
    unittest.main()
