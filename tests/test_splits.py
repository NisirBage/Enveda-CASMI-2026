"""Leakage and integrity tests for validation splits (skipped if the split files haven't been built).

Run from the project root:  python -m unittest discover -s tests -v
"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from casmi.splits import QUERY_SETS, load_query_set, splits_dir  # noqa: E402

SPECTRA = "data/interim/spectra_meta.parquet"
VERSION = next((v for v in ("v5", "v4", "v3", "v2", "v1") if os.path.exists(os.path.join(splits_dir(v), "manifest.json"))), "v1")
BUILT = os.path.exists(os.path.join(splits_dir(VERSION), "manifest.json")) and os.path.exists(SPECTRA)
if BUILT:
    import json

    _built_sets = set(json.load(open(os.path.join(splits_dir(VERSION), "manifest.json")))["summary"])
    SETS = tuple(n for n in QUERY_SETS if n in _built_sets)
else:
    SETS = ()


@unittest.skipUnless(BUILT, "splits / spectra_meta not built")
class TestSplitLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sp = pq.read_table(SPECTRA, columns=["row_id", "ingest_lib", "adduct", "is_timstof", "scoring_ik14"])
        cls.folds = pq.read_table(os.path.join(splits_dir(VERSION), "molecule_folds.parquet"),
                                  columns=["scoring_ik14", "p2_group", "p1_fold", "p2_fold"])
        cls.sets = {n: load_query_set(n, VERSION) for n in SETS}

    def _ref(self, qs):
        return self.sp.filter(qs.reference_mask(self.sp["row_id"], self.sp["scoring_ik14"]))

    def test_no_query_spectrum_in_reference(self):
        for name, qs in self.sets.items():
            ref = self._ref(qs)
            overlap = pc.sum(pc.is_in(ref["row_id"], qs.queries["row_id"])).as_py()
            self.assertEqual(overlap, 0, name)

    def test_novel_sets_remove_answer_molecules(self):
        for name in ("p1_random", "p1_nplike", "p2_nplike", "np_class2", "rare_np_class2", "pc_gap"):
            if name not in self.sets:
                continue
            qs = self.sets[name]
            ref = self._ref(qs)
            hits = pc.sum(pc.is_in(ref["scoring_ik14"], qs.molecules["scoring_ik14"])).as_py()
            self.assertEqual(hits, 0, name)

    def test_p2_removes_whole_scaffold_groups(self):
        qs = self.sets["p2_nplike"]
        g = dict(zip(self.folds["scoring_ik14"].to_pylist(), self.folds["p2_group"].to_pylist()))
        qgroups = {g[k] for k in qs.molecules["scoring_ik14"].to_pylist()}
        ref_keys = set(pc.unique(self._ref(qs)["scoring_ik14"]).to_pylist())
        self.assertFalse(any(g.get(k) in qgroups for k in ref_keys))

    def test_np_class1_keeps_other_library_copies(self):
        qs = self.sets["np_class1"]
        self.assertEqual(qs.molecules.num_rows, 250)
        ref = self._ref(qs)
        self.assertEqual(pc.sum(pc.equal(ref["ingest_lib"], "enveda-np-examples")).as_py() or 0, 0)
        present = set(pc.unique(ref["scoring_ik14"]).to_pylist())
        self.assertTrue(all(k in present for k in qs.molecules["scoring_ik14"].to_pylist()))

    @unittest.skipUnless(VERSION != "v1", "e180_class1 exists from v2")
    def test_e180_class1_keeps_only_non_e180_copies(self):
        qs = self.sets["e180_class1"]
        ref = self._ref(qs)
        mine = ref.filter(pc.is_in(ref["scoring_ik14"], qs.molecules["scoring_ik14"]))
        self.assertEqual(pc.sum(pc.equal(mine["ingest_lib"], "enveda-180")).as_py() or 0, 0)
        present = set(pc.unique(mine["scoring_ik14"]).to_pylist())
        self.assertTrue(all(k in present for k in qs.molecules["scoring_ik14"].to_pylist()))

    def test_query_spectra_are_timstof_test_adducts_of_answer(self):
        test_adducts = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
                        "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"}
        for name, qs in self.sets.items():
            rows = self.sp.filter(pc.is_in(self.sp["row_id"], qs.queries["row_id"]))
            self.assertEqual(rows.num_rows, qs.queries.num_rows, name)
            if name in ("rare_np_class2", "pc_gap"):  # by design: queried with the molecule's own non-timsTOF spectra
                self.assertFalse(any(rows["is_timstof"].to_pylist()), name)
            else:
                self.assertTrue(all(rows["is_timstof"].to_pylist()), name)
            self.assertTrue(set(rows["adduct"].to_pylist()) <= test_adducts, name)
            truth = dict(zip(rows["row_id"].to_pylist(), rows["scoring_ik14"].to_pylist()))
            for r, k in zip(qs.queries["row_id"].to_pylist(), qs.queries["scoring_ik14"].to_pylist()):
                self.assertEqual(truth[r], k)
            n = np.array(qs.molecules["n_query_spectra"].to_pylist())
            self.assertTrue((n >= 1).all() and (n <= 16).all(), name)

    def test_answer_smiles_reproduce_scoring_key(self):
        from casmi.identity import canonicalize_smiles_to_ik14

        rng = random.Random(0)
        for name, qs in self.sets.items():
            pairs = list(qs.answers.items())
            for k, smi in rng.sample(pairs, min(25, len(pairs))):
                self.assertEqual(canonicalize_smiles_to_ik14(smi), k, name)


if __name__ == "__main__":
    unittest.main()
