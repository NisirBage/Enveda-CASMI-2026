"""score_external must equal the COCONUT analog-transfer score, and merge() without external must be unchanged."""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from casmi.pipeline2 import merge, score_external, tanimoto  # noqa: E402


class TestExternal(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.nb = rng.integers(0, 256, (3, 256), dtype=np.uint8) & rng.integers(0, 256, (3, 256), dtype=np.uint8)
        self.w = np.array([0.9, 0.5, 0.2])
        self.fp = rng.integers(0, 256, (4, 256), dtype=np.uint8) & rng.integers(0, 256, (4, 256), dtype=np.uint8)
        self.mass = np.array([299.99, 300.0, 300.001, 301.0])
        self.scored = {"m1": {"mass": 300.0, "train": [("TRAINKEY", "CCO", 0.5, 1.0)], "coconut": [("COCO", "CCN", 0.4, 2.0)],
                              "pad": [], "nb": (self.nb, self.w), "exclude_fast": {"TRAINKEY", "COCO", "X1"}}}

    def test_score_equals_tanimoto_wmean(self):
        ext = score_external(self.scored, self.mass, ["X0", "X1", "X2", "X3"], ["a", "b", "c", "d"], self.fp,
                             np.array([0.0, 1.0, 2.0, 3.0]))["m1"]
        self.assertEqual([e[0] for e in ext], ["X2"])  # X0, X3 outside 10 ppm; X1 excluded
        exp = float(np.dot(self.w, tanimoto(self.fp[2], self.nb)) / self.w.sum())
        self.assertAlmostEqual(ext[0][2], exp, places=12)

    def test_arrow_inputs_and_load_external(self):
        import tempfile
        import pyarrow as pa
        import pyarrow.parquet as pq
        from casmi.pipeline2 import load_external
        fast, smi, nps = ["X0", "X1", "X2", "X3"], ["a", "b", "c", "d"], np.array([0.0, 1.0, 2.0, 3.0], np.float32)
        ref = score_external(self.scored, self.mass, fast, smi, self.fp, nps)
        d = tempfile.mkdtemp()
        p = os.path.join(d, "ext.parquet")
        pq.write_table(pa.table({"fast_ik14": fast, "smiles": smi, "mass": self.mass, "np_score": nps,
                                 "fp": pa.array([r.tobytes() for r in self.fp], pa.binary(256))}), p)
        self.assertEqual(score_external(self.scored, **load_external(p)), ref)

    def test_load_external_rejects_bad_records(self):
        import tempfile
        import pyarrow as pa
        import pyarrow.parquet as pq
        from casmi.pipeline2 import load_external
        fp = pa.array([bytes(256)] * 2, pa.binary(256))
        d = tempfile.mkdtemp()
        for name, cols in {"null_smiles": dict(smiles=["a", None]), "nan_mass": dict(mass=[1.0, float("nan")]),
                           "unsorted": dict(mass=[2.0, 1.0])}.items():
            base = dict(fast_ik14=["A", "B"], smiles=["a", "b"], mass=[1.0, 2.0], np_score=pa.array([0.1, 0.2], pa.float32()), fp=fp)
            base.update(cols)
            p = os.path.join(d, name + ".parquet")
            pq.write_table(pa.table(base), p)
            with self.assertRaises(ValueError, msg=name):
                load_external(p)

    def test_merge_default_and_tau(self):
        base = merge(self.scored, 1.5)
        self.assertEqual(base, merge(self.scored, 1.5, external={"m1": [("X2", "c", 0.99, 1.0, 2.0)]}, ext_tau=math.inf))
        r = merge(self.scored, 1.5, external={"m1": [("X2", "c", 0.99, 1.0, 2.0)]}, ext_tau=1.0)
        self.assertEqual(r["m1"][0], ("external", "X2", "c"))
        r = merge(self.scored, 1.5, external={"m1": [("X2", "c", 0.99, 1.0, 0.5)]}, ext_tau=1.0)
        self.assertNotIn("external", [x[0] for x in r["m1"]])


if __name__ == "__main__":
    unittest.main()
