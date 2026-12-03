"""sub005 inference: exp16b's LIN rule (sub002 score + b x fragment-explanation score) with precomputed fragments.

numpy + pyarrow only. The fragment asset (scripts/build_fragment_asset.py) stores casmi.fragments.fragment_masses for every structure
that can be a candidate; masses are int32 in 1e-5 Da and convert back to exactly the float64 values exp16/exp16b used.
rerank_lin reproduces experiments/exp16b/run.py rank_rule for rule LIN_b:
  items: training candidates (s1) and COCONUT candidates (lambda * s2), as pipeline2.merge;
  fragment score of a candidate = mean over the molecule's spectra (in the order given) of
  casmi.fragments.explanation_score(cleaned m/z, cleaned intensity, fragment masses, ionization mode); 0 if the molecule has no spectra;
  combined = base + b * fragment score; order by (-combined, |ppm|, hash); top 25, padded as merge.
A candidate SMILES missing from the asset raises KeyError (no silent zero).
"""

from __future__ import annotations

import os

import numpy as np
import pyarrow.parquet as pq

from casmi.fragments import explanation_score
from casmi.pipeline2 import MAX_GUESSES, _h


class FragmentAsset:
    def __init__(self, directory: str, prefix: str = "frag", only: set | None = None):
        """prefix: file names {prefix}_index.parquet / {prefix}_masses.parquet. only: keep just these SMILES (others raise KeyError),
        to bound memory for a large asset (sub007's PubChem fragments); masses are identical either way."""
        idx = pq.read_table(os.path.join(directory, f"{prefix}_index.parquet"))
        for c in idx.column_names:
            if idx[c].null_count:
                raise ValueError(f"{prefix}_index.parquet: nulls in {c!r}")
        masses = pq.read_table(os.path.join(directory, f"{prefix}_masses.parquet"))["mass_e5"].to_numpy()
        start, n = idx["start"].to_numpy(), idx["n"].to_numpy()
        if len(start) and int(start[-1] + n[-1]) != len(masses):
            raise ValueError("fragment index does not match the mass table")
        smiles = idx["smiles"].to_pylist()
        del idx
        if only is None:
            self.row = {s: i for i, s in enumerate(smiles)}
            self.start, self.n, self.masses_e5 = start, n, masses
            return
        keep = [i for i, s in enumerate(smiles) if s in only]
        self.row = {smiles[i]: j for j, i in enumerate(keep)}
        self.n = n[keep] if keep else np.zeros(0, n.dtype)
        self.start = (np.concatenate([[0], np.cumsum(self.n)[:-1]]) if keep else np.zeros(0)).astype(np.int64)
        self.masses_e5 = (np.concatenate([masses[int(start[i]):int(start[i]) + int(n[i])] for i in keep]) if keep
                          else np.zeros(0, masses.dtype))

    def masses(self, smiles: str) -> np.ndarray:
        i = self.row[smiles]  # KeyError if absent
        a = int(self.start[i])
        return self.masses_e5[a:a + int(self.n[i])].astype(np.int64) / 1e5


def query_spectra(test, cfg) -> dict:
    """{molecule_id: [(mz, intensity, mode), ...]} in table order, cleaned as pipeline2 (rel. intensity, max peaks, precursor margin)."""
    from casmi.spectra import clean_spectrum
    out = {}
    for mid, mzs, its, pmz, md in zip(test["molecule_id"].to_pylist(), test["ms2_mzs"].to_pylist(),
                                       test["ms2_normalized_intensities"].to_pylist(), test["precursor_mz"].to_pylist(),
                                       test["ionization_mode"].to_pylist()):
        mz, it = clean_spectrum(mzs or [], its or [], pmz, min_rel_intensity=cfg.min_rel_intensity, max_peaks=cfg.max_peaks,
                                precursor_margin=cfg.precursor_margin)
        out.setdefault(mid, []).append((np.asarray(mz, float), np.asarray(it, float), md))
    return out


def rerank_lin(scored: dict, spectra: dict, asset: FragmentAsset, lam: float, b: float, seed: int = 20261116) -> dict:
    """{mid: [(kind, id, smiles), ...]} (top 25), exp16b's LIN_b rule."""
    out = {}
    for mid, d in scored.items():
        items = [(s1, ppm, _h(k, seed), "train", k, smi) for k, smi, s1, ppm in d["train"]]
        items += [(lam * s2, ppm, _h(f, seed), "coconut", f, smi) for f, smi, s2, ppm in d["coconut"]]
        if not items:
            comb = []
        else:
            qs = spectra.get(mid, [])
            fs = [float(np.mean([explanation_score(mz, it, asset.masses(x[5]), md) for mz, it, md in qs])) if qs else 0.0
                  for x in items]
            comb = [x[0] + b * f for x, f in zip(items, fs)]
        order = sorted(range(len(items)), key=lambda i: (-comb[i], items[i][1], items[i][2]))
        ranked = [(items[i][3], items[i][4], items[i][5]) for i in order[:MAX_GUESSES]]
        have = {x[1] for x in ranked}
        for k, smi in d["pad"]:
            if len(ranked) >= MAX_GUESSES:
                break
            if k not in have:
                have.add(k)
                ranked.append(("train", k, smi))
        out[mid] = ranked
    return out
