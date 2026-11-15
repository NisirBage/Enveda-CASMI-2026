"""Tests reproducing the official metric notebook's doctests, plus edge cases of the scoring rules.

Run from the project root:  python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import rdkit  # noqa: E402

from casmi.identity import EXPECTED_RDKIT_VERSION, canonicalize_smiles_to_ik14  # noqa: E402
from casmi.metric import (  # noqa: E402
    HostVisibleError,
    ParticipantVisibleError,
    reciprocal_ranks,
    score,
)

SOLUTION = {"m_1": "CCO", "m_2": "c1ccccc1"}


class TestOfficialDoctests(unittest.TestCase):
    def test_rdkit_version_pinned(self):
        self.assertEqual(rdkit.__version__, EXPECTED_RDKIT_VERSION)

    def test_rank_positions(self):
        rows = [("m_1", "CCO;CC(=O)O"), ("m_2", "CC(=O)O;c1ccccc1")]
        self.assertAlmostEqual(score(SOLUTION, rows), 0.75)

    def test_no_hit_and_repeats(self):
        rows = [("m_1", "CC(=O)O"), ("m_2", "c1ccccc1;c1ccccc1;c1ccccc1")]
        self.assertAlmostEqual(score(SOLUTION, rows), 0.5)

    def test_stereo_ignored(self):
        self.assertEqual(score({"m_1": "C[C@H](N)C(=O)O"}, [("m_1", "CC(N)C(=O)O")]), 1.0)

    def test_stereo_tautomer_regression(self):
        # From the notebook: these canonicalize to different tautomers unless stereo is stripped first.
        sol = {"m_1": "C=C(C)C1CCC2CCC(=O)C=C2C1"}
        self.assertEqual(score(sol, [("m_1", "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1")]), 1.0)

    def test_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(ParticipantVisibleError, "Each molecule_id must appear exactly once"):
            score(SOLUTION, [("m_1", "CCO"), ("m_1", "CCO")])

    def test_too_many_guesses_rejected(self):
        with self.assertRaisesRegex(ParticipantVisibleError, "At most 2 semicolon-separated guesses per molecule_id, got 3 for m_1"):
            score(SOLUTION, [("m_1", "CCO;CCO;CCO")], max_rank=2)

    def test_unparseable_solution(self):
        with self.assertRaisesRegex(HostVisibleError, "could not be parsed"):
            score({"m_1": "not a molecule"}, [("m_1", "CCO")])


class TestScoringEdgeCases(unittest.TestCase):
    def test_null_rejected(self):
        with self.assertRaises(ParticipantVisibleError):
            score(SOLUTION, [("m_1", None)])

    def test_empty_guess_list_rejected(self):
        with self.assertRaisesRegex(ParticipantVisibleError, "No guesses"):
            score(SOLUTION, [("m_1", " ; ")])

    def test_empty_slots_do_not_use_rank(self):
        self.assertEqual(reciprocal_ranks({"m_1": "CCO"}, [("m_1", ";;CCO")])["m_1"], 1)

    def test_invalid_guess_uses_rank(self):
        self.assertEqual(reciprocal_ranks({"m_1": "CCO"}, [("m_1", "xyz;CCO")])["m_1"], 2)

    def test_missing_molecule_scores_zero(self):
        self.assertAlmostEqual(score(SOLUTION, [("m_1", "CCO")]), 0.5)

    def test_alternative_answers(self):
        self.assertEqual(score({"m_1": "CCO,c1ccccc1"}, [("m_1", "c1ccccc1")]), 1.0)

    def test_tautomers_match(self):
        # 2-hydroxypyridine and 2-pyridone are tautomers.
        self.assertEqual(canonicalize_smiles_to_ik14("Oc1ccccn1"), canonicalize_smiles_to_ik14("O=c1cccc[nH]1"))

    def test_glucose_example_from_overview(self):
        a = canonicalize_smiles_to_ik14("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O")
        b = canonicalize_smiles_to_ik14("OCC1OC(O)C(O)C(O)C1O")
        self.assertEqual(a, b)
        self.assertEqual(a, "WQZGKKKJIJFFOK")


if __name__ == "__main__":
    unittest.main()
