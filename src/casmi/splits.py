"""Load the versioned validation query sets built by scripts/build_splits.py.

Each query set defines:
  - query spectra (row_ids into train.parquet) and their answer molecule (scoring_ik14, answer_smiles)
  - the reference rule: which training spectra may be used as the searchable library and training data.
    A spectrum is in the reference iff its row_id isn't an excluded row AND its scoring_ik14 isn't an excluded molecule.

Every experiment must take its reference spectra from `reference_mask()`, never from its own filtering.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

QUERY_SETS = ("np_class1", "p1_random", "p1_nplike", "p2_nplike", "e180_class1", "np_class2",
              "rare_np_class2", "pc_gap")  # e180: v2+, np_class2: v3+, rare_np_class2: v4+ (non-timsTOF queries), pc_gap: v5+


def splits_dir(version: str = "v1") -> str:
    return os.path.join("data", "processed", f"splits_{version}")


@dataclass
class QuerySet:
    name: str
    queries: pa.Table          # row_id, scoring_ik14
    molecules: pa.Table        # scoring_ik14, answer_smiles, n_query_spectra, np_score, mass, ref_has_* flags
    excluded_rows: np.ndarray  # int64 row_ids
    excluded_molecules: set[str]

    @property
    def answers(self) -> dict[str, str]:
        """scoring_ik14 -> answer SMILES, in the form casmi.metric.score() expects."""
        return dict(zip(self.molecules["scoring_ik14"].to_pylist(), self.molecules["answer_smiles"].to_pylist()))

    def reference_mask(self, row_id: pa.Array | np.ndarray, scoring_ik14: pa.Array) -> np.ndarray:
        """Boolean mask over spectra: True if the spectrum may be used as reference/training data."""
        row_id = pa.array(row_id) if isinstance(row_id, np.ndarray) else row_id
        bad_row = pc.is_in(row_id, pa.array(self.excluded_rows, pa.int64()))
        bad_mol = pc.is_in(scoring_ik14, pa.array(sorted(self.excluded_molecules), pa.string()))
        return ~(bad_row.to_numpy(zero_copy_only=False) | bad_mol.to_numpy(zero_copy_only=False))


def load_query_set(name: str, version: str = "v1") -> QuerySet:
    if name not in QUERY_SETS:
        raise ValueError(f"unknown query set {name!r}; choose from {QUERY_SETS}")
    d = splits_dir(version)
    flt = pc.field("query_set") == name
    q = pq.read_table(os.path.join(d, "queries.parquet"), filters=flt).drop_columns(["query_set"])
    m = pq.read_table(os.path.join(d, "query_molecules.parquet"), filters=flt).drop_columns(["query_set"])
    ex = pq.read_table(os.path.join(d, "exclusions.parquet"), filters=flt)
    kinds = ex["kind"].to_pylist()
    vals = ex["key"].to_pylist()
    rows = np.array([int(v) for k, v in zip(kinds, vals) if k == "row"], dtype=np.int64)
    mols = {v for k, v in zip(kinds, vals) if k == "molecule"}
    return QuerySet(name, q, m, rows, mols)
