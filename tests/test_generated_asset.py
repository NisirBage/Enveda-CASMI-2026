"""Generated-candidate asset (scripts/build_generated_asset.py) and RDKit-free retrieval (casmi.generated)."""

import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

PARENTS = ["Oc1ccc(C=CC(=O)O)cc1", "COc1ccc(C=CC(=O)O)cc1", "not_a_smiles", "C", "Oc1ccc(C=CC(=O)O)cc1O"]


class TestGeneratedAsset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        smap = os.path.join(cls.d, "smap.parquet")
        pq.write_table(pa.table({"normalized_smiles": PARENTS}), smap)
        cls.out = os.path.join(cls.d, "gen")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "build_generated_asset.py"), "--smap", smap,
                            "--out", cls.out, "--workers", "2", "--batch", "2"], capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-2000:]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, ignore_errors=True)

    def test_statuses_and_csr(self):
        par = pq.read_table(os.path.join(self.out, "gen_parents.parquet")).to_pydict()
        self.assertEqual(par["smiles"], PARENTS)
        self.assertEqual(par["status"][2], "parse_failure")
        self.assertEqual(par["status"][3], "no_products")
        prov = pq.read_table(os.path.join(self.out, "gen_provenance.parquet")).to_pydict()
        self.assertEqual(sum(par["n_products"]), len(prov["prov_id"]))
        for i, (a, n) in enumerate(zip(par["prov_start"], par["n_products"])):
            self.assertEqual(prov["parent_id"][a:a + n], [i] * n)
            self.assertEqual(prov["ord"][a:a + n], list(range(n)))

    def test_retrieval_equals_edit_products(self):
        from casmi.generate import edit_products
        from casmi.generated import GeneratedAsset
        A = GeneratedAsset(self.out)
        for s in PARENTS:
            got = [(r, smi, m, k) for r, smi, m, k, _ in A.products_of(s)]
            self.assertEqual(got, edit_products(s), s)
        prods = pq.read_table(os.path.join(self.out, "gen_products.parquet"))
        self.assertEqual(prods.num_rows, len(set(prods["smiles"].to_pylist())))  # stored once per SMILES
        with self.assertRaises(KeyError):
            A.products_of("CCCCCCCC")  # not a parent: hard error, no fallback

    def test_candidate_walk_and_score(self):
        from casmi.generate import edit_products
        from casmi.generated import GeneratedAsset, generated_candidates, score_generated
        A = GeneratedAsset(self.out)
        # query mass = caffeic acid (hydroxylation product of p-coumaric acid; also the 5th parent)
        target = [p for p in edit_products(PARENTS[0]) if p[0] == "aromatic hydroxylation"][0]
        m = target[2]
        nb_fp = np.zeros((2, 256), np.uint8)
        scored = {"q": {"mass": m, "nb_struct": [("K0", PARENTS[0]), ("K1", PARENTS[1])], "exclude_fast": set(),
                        "nb": (nb_fp, np.array([0.9, 0.4]))}}
        c = generated_candidates(scored, A)["q"]
        exp = []
        seen = set()
        for _, s in scored["q"]["nb_struct"]:
            for rule, smi, mass, key in edit_products(s):
                if abs(mass - m) / m * 1e6 <= 10 and key not in seen:
                    seen.add(key)
                    exp.append((key, smi, abs(mass - m) / m * 1e6, rule))
        self.assertEqual([x[:4] for x in c], exp)
        self.assertTrue(any(x[0] == target[3] for x in c))
        e = score_generated(scored, {"q": c}, A)["q"]
        self.assertEqual([x[:2] for x in e], [x[:2] for x in c])
        self.assertTrue(all(x[4] == 0.0 and not math.isnan(x[2]) for x in e))


if __name__ == "__main__":
    unittest.main()
