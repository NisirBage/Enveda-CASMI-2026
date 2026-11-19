"""Rule-based single-edit generator (casmi.generate): known edits must produce the expected products."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def keys_by_rule(smiles):
    from casmi.generate import edit_products
    out = {}
    for rule, smi, mass, key in edit_products(smiles):
        out.setdefault(rule, set()).add(key)
    return out


def ik(smiles):
    from rdkit import Chem
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]


class TestGenerate(unittest.TestCase):
    def test_methylation_and_glycoside_round_trip(self):
        phenol = "Oc1ccc(C=CC(=O)O)cc1"  # p-coumaric acid
        k = keys_by_rule(phenol)
        self.assertIn(ik("COc1ccc(C=CC(=O)O)cc1"), k["O-methylation"])
        self.assertIn(ik("OC(=O)C=Cc1ccc(OC2OC(CO)C(O)C(O)C2O)cc1"), k["O-hexosylation"])
        self.assertIn(ik("OC(=O)CCc1ccc(O)cc1"), k["C=C reduction"])
        self.assertIn(ik("O=C(O)C=Cc1ccc(O)c(O)c1"), k["aromatic hydroxylation"])  # caffeic acid
        self.assertIn(ik("Oc1ccc(C=CC(=O)NCC(=O)O)cc1"), k["glycine conjugation"])
        # carboxylic OH must not be methylated / glycosylated by the O-rules
        self.assertNotIn(ik("Oc1ccc(C=CC(=O)OC)cc1"), k.get("O-methylation", set()))
        glc = keys_by_rule("OC(=O)C=Cc1ccc(OC2OC(CO)C(O)C(O)C2O)cc1")
        self.assertIn(ik(phenol), glc["de-hexosylation"])

    def test_parent_excluded_and_dedup(self):
        from casmi.generate import edit_products
        prods = edit_products("CCO")
        keys = [p[3] for p in prods]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertNotIn(ik("CCO"), keys)
        self.assertEqual(edit_products("not a smiles"), [])


if __name__ == "__main__":
    unittest.main()
