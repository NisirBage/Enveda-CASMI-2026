"""Adduct mass table checks against hand-computed values (caffeine, C8H10N4O2, monoisotopic 194.080376)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from casmi.adducts import ADDUCT_SHIFT, neutral_mass  # noqa: E402

M = 194.080376


class TestAdducts(unittest.TestCase):
    def test_all_ten_test_adducts_supported(self):
        self.assertEqual(len(ADDUCT_SHIFT), 10)

    def test_known_ions(self):
        expected_mz = {"[M+H]+": 195.087652, "[M+Na]+": 217.069597, "[M-H]-": 193.073100,
                       "[M+CH2O2-H]-": 239.078579, "[M-H2O+H]+": 177.077088}
        for ad, mz in expected_mz.items():
            self.assertAlmostEqual(neutral_mass(mz, ad), M, delta=M * 1e-6, msg=ad)

    def test_unknown_adduct_is_nan(self):
        self.assertNotEqual(neutral_mass(200.0, "[2M+H]+"), neutral_mass(200.0, "[2M+H]+"))


if __name__ == "__main__":
    unittest.main()
