"""Unit tests for the PubChem stage 1-2 filter rules and the end-to-end script on synthetic inputs."""

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from casmi.pubchem_filter import (  # noqa: E402
    MASS_HI, MASS_LO, merge_join, parse_mass_line, parse_smiles_line, stage1_reason, stage2_reason)

ROOT = os.path.join(os.path.dirname(__file__), "..")


class TestStage1(unittest.TestCase):
    def test_mass_boundaries(self):
        self.assertIsNone(stage1_reason("C9H17NO4", MASS_LO))
        self.assertIsNone(stage1_reason("C9H17NO4", MASS_HI))
        self.assertEqual(stage1_reason("C9H17NO4", MASS_LO - 1e-6), "mass_out_of_range")
        self.assertEqual(stage1_reason("C9H17NO4", MASS_HI + 1e-6), "mass_out_of_range")
        self.assertIsNone(stage1_reason("C7H8O4", 157.0))
        self.assertIsNone(stage1_reason("C60H100O30", 1159.0))

    def test_elements(self):
        self.assertIsNone(stage1_reason("C10H12BrClFINO2PS", 500.0))
        self.assertEqual(stage1_reason("C6H5DyO7", 400.0), "disallowed_element")  # Dy is not D or H
        self.assertEqual(stage1_reason("C6H18Si2O", 300.0), "disallowed_element")
        self.assertEqual(stage1_reason("H2O4S", 300.0), "no_carbon")
        self.assertEqual(stage1_reason("C9H18NO4+", 204.1), "charged")
        self.assertEqual(stage1_reason("C3H2O5-2", 300.0), "charged")
        self.assertEqual(stage1_reason("C6H12O6 x", 180.06), "unparseable_formula")

    def test_parse_mass_line(self):
        self.assertEqual(parse_mass_line("3\tC7H8O4\t156.04225873\t156.04225873\n")[0], (3, "C7H8O4", 156.04225873))
        self.assertEqual(parse_mass_line("3\tC7H8O4\n"), (None, "too_few_fields"))
        self.assertEqual(parse_mass_line("x\tC7H8O4\t156\t156\n"), (None, "bad_cid"))
        self.assertEqual(parse_mass_line("3\tC7H8O4\tnan\t156\n"), (None, "bad_mass"))
        self.assertEqual(parse_mass_line("3\t\t156\t156\n"), (None, "empty_formula"))


class TestStage2(unittest.TestCase):
    def test_components_and_isotopes(self):
        self.assertIsNone(stage2_reason("CC(=O)OC(CC(=O)[O-])C[N+](C)(C)C"))  # zwitterion is one component
        self.assertEqual(stage2_reason("CCO.Cl"), "multi_component")
        self.assertEqual(stage2_reason("[2H]C([2H])O"), "isotope_labelled")
        self.assertEqual(stage2_reason("[13CH3]O"), "isotope_labelled")
        self.assertIsNone(stage2_reason("C[C@H](N)C(=O)O"))  # stereo brackets aren't isotopes

    def test_parse_smiles_line(self):
        self.assertEqual(parse_smiles_line("7\tCCO\n")[0], (7, "CCO"))
        self.assertEqual(parse_smiles_line("7 CCO\n"), (None, "no_tab"))
        self.assertEqual(parse_smiles_line("7\t  \n"), (None, "empty_smiles"))
        self.assertEqual(parse_smiles_line("x\tCCO\n"), (None, "bad_cid"))


class TestMergeJoin(unittest.TestCase):
    def test_inner_join_and_unmatched(self):
        lo, ro = [], []
        out = list(merge_join(iter([(1, "a"), (3, "b"), (5, "c")]), iter([(1, "x"), (2, "y"), (5, "z")]),
                              lo.append, ro.append))
        self.assertEqual([(l[0], r[1]) for l, r in out], [(1, "x"), (5, "z")])
        self.assertEqual([x[0] for x in lo], [3])
        self.assertEqual([x[0] for x in ro], [2])

    def test_rejects_duplicates_and_disorder(self):
        with self.assertRaises(ValueError):
            list(merge_join(iter([(1,), (1,)]), iter([(1,), (2,)])))
        with self.assertRaises(ValueError):
            list(merge_join(iter([(1,), (2,)]), iter([(2,), (1,), (3,)])))


class TestEndToEnd(unittest.TestCase):
    """Run scripts/filter_pubchem.py on tiny synthetic inputs, twice, and check counts and determinism."""

    def _make(self, d):
        mass = ["1\tC9H17NO4\t203.11575802\t203.11575802", "2\tC9H18NO4+\t204.12\t204.12",
                "3\tC2H6O\t46.04\t46.04", "4\tC6H5DyO7\t400.0\t400.0", "5\tC7H8O4\t156.99\t156.99",
                "garbage line", "6\tC10H10O2\t162.07\t162.07", "8\tC12H22O11\t342.12\t342.12"]
        smiles = ["1\tCC(=O)OC(CC(=O)[O-])C[N+](C)(C)C", "2\tCC(=O)OC(CC(=O)O)C[N+](C)(C)C", "3\tCCO",
                  "5\tOC1C=CC=C(C(=O)O)C1O", "6\tCCO.CC", "7\tCCC", "8\t[2H]OC1OC(CO)C(O)C(O)C1O"]
        for name, rows in (("CID-Mass.gz", mass), ("CID-SMILES.gz", smiles)):
            p = os.path.join(d, name)
            with gzip.open(p, "wt", encoding="utf-8") as fh:
                fh.write("\n".join(rows) + "\n")
            with open(p + ".md5", "w") as fh:
                fh.write(hashlib.md5(open(p, "rb").read()).hexdigest() + "  " + name + "\n")

    def test_run_twice_is_deterministic(self):
        d = tempfile.mkdtemp()
        try:
            self._make(d)
            outs = []
            for _ in range(2):
                r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "filter_pubchem.py"), "--dir", d,
                                    "--chunk", "2", "--force"], capture_output=True, text=True, cwd=ROOT)
                self.assertEqual(r.returncode, 0, r.stderr[-2000:])
                m = json.load(open(os.path.join(d, "stage2_manifest.json")))
                outs.append(m["stage2"]["output_sha256"])
            self.assertEqual(outs[0], outs[1])
            self.assertEqual(m["stage1"]["kept"], 4)  # CIDs 1, 5, 6, 8
            self.assertEqual(m["stage1"]["malformed"]["too_few_fields"], 1)
            self.assertEqual(m["stage1"]["rejected"], {"charged": 1, "mass_out_of_range": 1, "disallowed_element": 1})
            self.assertEqual(m["stage2"]["kept"], 2)  # CIDs 1 and 5
            self.assertEqual(m["stage2"]["rejected"], {"multi_component": 1, "isotope_labelled": 1})
            self.assertEqual(m["stage2"]["smiles_without_stage1_match"], 3)  # 2, 3, 7 (not kept or not in CID-Mass)
            self.assertEqual(m["stage2"]["stage1_without_smiles"], 0)
        finally:
            shutil.rmtree(d, ignore_errors=True)



class TestFormulaPrefilter(unittest.TestCase):
    def test_features(self):
        from casmi.pubchem_filter import formula_features
        f = formula_features("C6H12O6")  # glucose: DBE 1
        self.assertEqual(f["F"], 0)
        self.assertAlmostEqual(f["H_per_C"], 2.0)
        self.assertAlmostEqual(f["O_per_C"], 1.0)
        self.assertAlmostEqual(f["DBE_per_C"], 1 / 6)
        g = formula_features("C7H5ClF3N")  # DBE = 7 - 9/2 + 1/2 + 1 = 4
        self.assertEqual(g["halogens"], 4)
        self.assertAlmostEqual(g["DBE_per_C"], 4 / 7)
        self.assertIsNone(formula_features("H2O4S"))

    def test_bounds(self):
        from casmi.pubchem_filter import formula_features, passes_prefilter
        b = {"F": [None, 0], "H_per_C": [0.5, 3.0]}
        self.assertTrue(passes_prefilter(formula_features("C6H12O6"), b))
        self.assertFalse(passes_prefilter(formula_features("C7H5ClF3N"), b))
        self.assertFalse(passes_prefilter(formula_features("C20H2O"), b))  # H/C 0.1 below the lower bound
        self.assertFalse(passes_prefilter(None, b))


if __name__ == "__main__":
    unittest.main()
