"""exp18: RDKit-free candidate features and a pairwise logistic reranker (numpy only).

spectrum_features: for one cleaned query spectrum and one candidate's fragment masses, the explanation variants
  f_sqrt (= casmi.fragments.explanation_score), f_count, f_int, f_noshift, f_top5 (definitions in experiments/exp18/config.json).
candidate_features: per query molecule, a matrix of the 11 pre-registered features for its training + COCONUT candidates.
PairwiseLogistic: L2 pairwise logistic regression on standardized feature differences, fitted by Newton's method.
"""

from __future__ import annotations

import math

import numpy as np

from casmi.fragments import H_SHIFTS, M_PROTON

FEATURES = ["base", "is_coconut", "abs_ppm", "f_sqrt", "f_count", "f_int", "f_noshift", "f_top5", "log_nfrag", "pct_base", "pct_fsqrt"]


def _hits(mz, ions, tol):
    if ions.size == 0:
        return np.zeros(len(mz), bool)
    j = np.searchsorted(ions, mz)
    lo = np.abs(mz - ions[np.clip(j - 1, 0, len(ions) - 1)])
    hi = np.abs(ions[np.clip(j, 0, len(ions) - 1)] - mz)
    return np.minimum(lo, hi) <= tol


def spectrum_features(mz, intensity, frag, mode, tol=0.01):
    """(f_sqrt, f_count, f_int, f_noshift, f_top5) for one spectrum; zeros if no peaks, no positive weight or no fragments."""
    mz = np.asarray(mz, float)
    it = np.clip(np.asarray(intensity, float), 0, None)
    w = np.sqrt(it)
    if mz.size == 0 or w.sum() <= 0 or frag.size == 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    charge = M_PROTON if mode == "positive" else -M_PROTON
    ions = np.sort((frag[:, None] + H_SHIFTS[None, :]).ravel() + charge)
    hit = _hits(mz, ions, tol)
    hit0 = _hits(mz, np.sort(frag + charge), tol)
    top = np.argsort(-it, kind="stable")[:5]
    return (float(w[hit].sum() / w.sum()), float(hit.mean()), float(it[hit].sum() / it.sum()) if it.sum() > 0 else 0.0,
            float(w[hit0].sum() / w.sum()), float(hit[top].mean()))


def _pct(v):
    n = len(v)
    o = sorted(range(n), key=lambda i: -v[i])
    p = [0.0] * n
    for r, i in enumerate(o):
        p[i] = 1.0 - r / (n - 1) if n > 1 else 1.0
    return p


def candidate_features(d: dict, spectra: list, masses_of, lam: float):
    """items [(base, ppm, kind, id, smiles)] and an (n, 11) feature matrix for one query molecule's training + COCONUT candidates."""
    items = [(s1, ppm, "train", k, smi) for k, smi, s1, ppm in d["train"]]
    items += [(lam * s2, ppm, "coconut", f, smi) for f, smi, s2, ppm in d["coconut"]]
    if not items:
        return items, np.zeros((0, len(FEATURES)))
    rows = []
    for base, ppm, kind, ident, smi in items:
        fr = masses_of(smi)
        sf = [spectrum_features(mz, it, fr, md) for mz, it, md in spectra]
        # per-feature mean of a Python list, exactly as casmi.fragrank.rerank_lin averages f_sqrt (bit-identical sub005 scores)
        f = [float(np.mean([s[j] for s in sf])) for j in range(5)] if sf else [0.0] * 5
        rows.append([base, 1.0 if kind == "coconut" else 0.0, abs(ppm), *f, math.log1p(fr.size)])
    X = np.array(rows, dtype=float)
    X = np.column_stack([X, _pct(X[:, 0].tolist()), _pct(X[:, 3].tolist())])
    return items, X


class PairwiseLogistic:
    def __init__(self, l2: float, features: list | None = None):
        self.l2 = l2
        self.features = list(features) if features is not None else FEATURES
        self.mu = None
        self.sd = None
        self.w = None

    def fit(self, queries):
        """queries: list of (X, pos_index). Pairs: positive minus every other candidate."""
        allX = np.vstack([X for X, _ in queries])
        self.mu = allX.mean(axis=0)
        self.sd = allX.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        D = np.vstack([((X - self.mu) / self.sd)[p][None, :] - np.delete((X - self.mu) / self.sd, p, axis=0) for X, p in queries if len(X) > 1])
        w = np.zeros(D.shape[1])
        for _ in range(50):
            z = D @ w
            p = 1.0 / (1.0 + np.exp(-z))
            g = -D.T @ (1 - p) + self.l2 * w
            H = (D * (p * (1 - p))[:, None]).T @ D + self.l2 * np.eye(len(w))
            step = np.linalg.solve(H, g)
            w -= step
            if np.max(np.abs(step)) < 1e-10:
                break
        self.w = w
        return self

    def score(self, X):
        return ((X - self.mu) / self.sd) @ self.w

    def to_dict(self):
        return {"l2": self.l2, "mu": self.mu.tolist(), "sd": self.sd.tolist(), "w": self.w.tolist(), "features": self.features}

    @classmethod
    def from_dict(cls, d):
        m = cls(d["l2"], d.get("features"))
        m.mu, m.sd, m.w = np.array(d["mu"]), np.array(d["sd"]), np.array(d["w"])
        return m


# ---- exp20: PubChem candidates (12 features) ------------------------------------------------------------------------------
FEATURES_PC = FEATURES + ["is_pubchem"]


def pubchem_rows(external: list, spectra: list, masses_of, lam: float):
    """items [(base, ppm, 'pubchem', fast, smiles)] and an (n, 9) matrix of the per-candidate exp18 columns (base .. log_nfrag) for
    PubChem candidates from pipeline2.score_external [(fast, smiles, s2, ppm, np_score)]; computed exactly as candidate_features."""
    items, rows = [], []
    for f, smi, s2, ppm, _ in external:
        base = lam * s2
        fr = masses_of(smi)
        sf = [spectrum_features(mz, it, fr, md) for mz, it, md in spectra]
        fv = [float(np.mean([s[j] for s in sf])) for j in range(5)] if sf else [0.0] * 5
        items.append((base, ppm, "pubchem", f, smi))
        rows.append([base, 0.0, abs(ppm), *fv, math.log1p(fr.size)])
    return items, np.array(rows, dtype=float).reshape(len(rows), 9)


def combine_pc(items_b: list, X11: np.ndarray, items_p: list, R: np.ndarray):
    """Training + COCONUT items with their candidate_features matrix, plus PubChem items with pubchem_rows' matrix -> all items and
    an (n, 12) matrix in FEATURES_PC order; rank percentiles recomputed over all candidates of the query."""
    items = list(items_b) + list(items_p)
    if not items:
        return items, np.zeros((0, len(FEATURES_PC)))
    B = np.vstack([np.asarray(X11, float).reshape(len(items_b), len(FEATURES))[:, :9], R.reshape(len(items_p), 9)])
    isp = np.array([0.0] * len(items_b) + [1.0] * len(items_p))
    X = np.column_stack([B, _pct(B[:, 0].tolist()), _pct(B[:, 3].tolist()), isp])
    return items, X
