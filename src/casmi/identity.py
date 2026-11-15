"""Scoring identity for CASMI 2026, ported verbatim from the official metric notebook.

Source: https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank (version 14).

A guess matches the answer when both reduce to the same InChIKey14 after this pipeline:
    MolFromSmiles -> RemoveStereochemistry -> TautomerEnumerator().Canonicalize -> MolToInchiKey[:14]

The official answer key is canonicalized with RDKit 2026.03.3, and RDKit's tautomer output changes
between releases. So by default importing this module fails on any other version. Set the
environment variable CASMI_ALLOW_RDKIT_MISMATCH=1 to downgrade that failure to a warning.
Results computed under a mismatched version are diagnostic only.
"""

from __future__ import annotations

import os
import warnings

import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

EXPECTED_RDKIT_VERSION = "2026.03.3"

if rdkit.__version__ != EXPECTED_RDKIT_VERSION:
    _msg = (
        f"RDKit version mismatch: scorer={EXPECTED_RDKIT_VERSION}, installed={rdkit.__version__}. "
        "Tautomer canonicalization may differ from the official metric."
    )
    if os.environ.get("CASMI_ALLOW_RDKIT_MISMATCH") == "1":
        warnings.warn(_msg, UserWarning)
    else:
        raise ImportError(_msg + " Install rdkit==2026.3.3 or set CASMI_ALLOW_RDKIT_MISMATCH=1.")

RDLogger.DisableLog("rdApp.*")

# Default parameters, exactly as the scorer uses them.
_tautomer_canonicalizer = rdMolStandardize.TautomerEnumerator()


def canonicalize_smiles_to_ik14(smiles: str) -> str | None:
    """Return the scoring InChIKey14 of a SMILES string, or None if it can't be processed.

    Stereochemistry is removed *before* tautomer canonicalization (as the official metric does),
    because a stereocentre can pin a double bond and change the canonical tautomer.
    """
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        canonical_mol = _tautomer_canonicalizer.Canonicalize(mol)
        inchikey = Chem.MolToInchiKey(canonical_mol)
        return inchikey[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def heavy_atom_composition(smiles: str) -> tuple | None:
    """Heavy-atom element counts (no H, charge ignored) as a hashable key, or None if parsing fails.

    This is the scorer's cheap pre-filter: two structures can only share a scoring IK14 if their
    heavy-atom composition is equal. It does NOT compare full formulas, because protomers share an
    IK14 while differing in H count.
    """
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != "H":
            counts[sym] = counts.get(sym, 0) + 1
    return tuple(sorted(counts.items()))
