"""Stage 1 candidate generation: training structures within a ppm window of the query molecule's neutral mass.

Used from exp02 onwards. It reproduces exp01b's logic: reference-only popularity, median neutral mass over the query spectra,
and one candidate per scoring_ik14.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left, bisect_right

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from casmi.adducts import neutral_mass, ppm
from casmi.splits import QuerySet


def stable_hash(key: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha1(f"{seed}:{key}".encode()).digest()[:8], "big")


class CandidateIndex:
    """Candidate pool for one query set: molecules with at least one reference spectrum under the set's reference rule."""

    def __init__(self, qs: QuerySet, spectra_meta: pa.Table, molecules: pa.Table):
        ref_mask = qs.reference_mask(spectra_meta["row_id"], spectra_meta["scoring_ik14"])
        self.ref = spectra_meta.filter(pa.array(ref_mask))
        cnt = self.ref.group_by("scoring_ik14", use_threads=False).aggregate(
            [("ingest_lib", "count_distinct"), ("row_id", "count")])
        self.n_ref_libs = dict(zip(cnt["scoring_ik14"].to_pylist(), cnt["ingest_lib_count_distinct"].to_pylist()))
        self.n_ref_spectra = dict(zip(cnt["scoring_ik14"].to_pylist(), cnt["row_id_count"].to_pylist()))
        keys = molecules["scoring_ik14"].to_pylist()
        mass = molecules["rep_exact_mass"].to_numpy()
        self.smiles = dict(zip(keys, molecules["rep_smiles"].to_pylist()))
        self.mass = dict(zip(keys, mass.tolist()))
        pool = sorted((self.mass[k], k) for k in self.n_ref_libs)
        self._pool_mass = [m for m, _ in pool]
        self._pool_keys = [k for _, k in pool]

    def window(self, neutral: float, ppm_window: float) -> list[str]:
        lo, hi = neutral * (1 - ppm_window * 1e-6), neutral * (1 + ppm_window * 1e-6)
        return self._pool_keys[bisect_left(self._pool_mass, lo):bisect_right(self._pool_mass, hi)]

    def popularity_key(self, k: str) -> tuple[int, int]:
        return (self.n_ref_libs.get(k, 0), self.n_ref_spectra.get(k, 0))

    def ppm_to(self, neutral: float, k: str) -> float:
        return ppm(neutral, self.mass[k])


def molecule_neutral_masses(query_rows: pa.Table) -> dict[str, float]:
    """Median neutral mass over each query molecule's spectra (rows need scoring_ik14, precursor_mz, adduct)."""
    by: dict[str, list[float]] = {}
    for k, mz, ad in zip(query_rows["scoring_ik14"].to_pylist(), query_rows["precursor_mz"].to_pylist(),
                         query_rows["adduct"].to_pylist()):
        by.setdefault(k, []).append(neutral_mass(mz, ad))
    return {k: float(np.nanmedian(v)) for k, v in by.items()}
