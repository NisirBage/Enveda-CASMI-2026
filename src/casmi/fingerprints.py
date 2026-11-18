"""Morgan radius-2, 2048-bit fingerprints packed to 256 bytes (RDKit bit order), identical to
scripts/build_submission_assets.py so that PubChem and COCONUT/training fingerprints are comparable."""

from __future__ import annotations

import numpy as np

FP_BYTES = 256
_gen = None


def morgan_fp_bytes(smiles: str) -> bytes:
    global _gen
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    if _gen is None:
        _gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return bytes(FP_BYTES)
    arr = np.zeros((2048,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(_gen.GetFingerprint(m), arr)
    return np.packbits(arr).tobytes()
