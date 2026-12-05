"""exp22: spectrum -> Morgan fingerprint model (numpy MLP) and the fingerprint reranker features. numpy only.

Input encoding (experiments/exp22/config.json): per cleaned spectrum (casmi.spectra.clean_spectrum, pipeline2 Config), w = sqrt(relative
intensity); 1200 floor(m/z) bins of sum w, 1200 bins of sum w * frac(m/z), 500 floor(precursor - m/z) bins of sum w, ionization mode,
14-way adduct one-hot, precursor/1000, peak count/50 -> DIM = 2918.
Model: DIM -> 1024 ReLU -> 1024 ReLU -> 2048 sigmoid (float32).
Features for one query (predicted bit probabilities p, mean over its spectra) and candidate fingerprints C (n, 2048 in {0,1}):
  fp_tani = C.p / (sum p + sum C - C.p);  fp_ll = mean over bits of C log p + (1-C) log(1-p), p clipped to [1e-4, 1-1e-4];
  pct_fptani = rank percentile of fp_tani within the query.
"""

from __future__ import annotations

import numpy as np

from casmi.rerank_features import FEATURES, _pct

N_MZ, N_NL = 1200, 500
ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
           "[2M+Na]+", "[2M+H]+", "[2M-H]-"]
N_ADD = len(ADDUCTS) + 1
O_DEF, O_NL = N_MZ, 2 * N_MZ
O_MODE = 2 * N_MZ + N_NL
O_ADD = O_MODE + 1
O_PMZ = O_ADD + N_ADD
O_NPK = O_PMZ + 1
DIM = O_NPK + 1
NBITS = 2048
FEATURES_FP = FEATURES + ["fp_tani", "fp_ll", "pct_fptani"]


def adduct_code(adduct: str) -> int:
    try:
        return ADDUCTS.index(adduct)
    except ValueError:
        return len(ADDUCTS)


def encode(offsets, mz, w, pmz, pos, acode, idx) -> np.ndarray:
    """Dense float32 inputs (len(idx), DIM) for spectra idx of a flat store (offsets into mz/w; per-spectrum pmz, pos, acode)."""
    idx = np.asarray(idx, np.int64)
    b = len(idx)
    X = np.zeros((b, DIM), np.float32)
    st, en = offsets[idx], offsets[idx + 1]
    n = en - st
    tot = int(n.sum())
    if tot:
        row = np.repeat(np.arange(b), n)
        pk = np.repeat(st - np.concatenate([[0], np.cumsum(n)[:-1]]), n) + np.arange(tot)
        m = mz[pk].astype(np.float64)
        ww = w[pk].astype(np.float32)
        fb = np.floor(m).astype(np.int64)
        ok = (fb >= 0) & (fb < N_MZ)
        np.add.at(X, (row[ok], fb[ok]), ww[ok])
        np.add.at(X, (row[ok], O_DEF + fb[ok]), (ww[ok] * (m[ok] - fb[ok])).astype(np.float32))
        nl = np.floor(pmz[idx][row] - m).astype(np.int64)
        ok = (nl >= 0) & (nl < N_NL)
        np.add.at(X, (row[ok], O_NL + nl[ok]), ww[ok])
    X[:, O_MODE] = pos[idx]
    X[np.arange(b), O_ADD + acode[idx]] = 1.0
    X[:, O_PMZ] = pmz[idx] / 1000.0
    X[:, O_NPK] = n / 50.0
    return X


def encode_spectra(spectra) -> np.ndarray:
    """spectra: list of (mz, intensity [max 1], precursor_mz, mode, adduct) already cleaned -> (n, DIM)."""
    lens = [len(s[0]) for s in spectra]
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    mz = np.concatenate([np.asarray(s[0], np.float64) for s in spectra]) if spectra else np.zeros(0)
    # w = sqrt of the float32 cleaned intensity, computed in float32 (identical to the training store)
    w = np.sqrt(np.clip(np.concatenate([np.asarray(s[1], np.float32) for s in spectra]), 0, None)) if spectra else np.zeros(0, np.float32)
    pmz = np.array([s[2] for s in spectra], np.float64)
    pos = np.array([1.0 if s[3] == "positive" else 0.0 for s in spectra], np.float32)
    ac = np.array([adduct_code(s[4]) for s in spectra], np.int64)
    return encode(off, mz, w, pmz, pos, ac, np.arange(len(spectra)))


class FPModel:
    def __init__(self, params: dict):
        self.p = {k: np.asarray(v, np.float32) for k, v in params.items()}

    @staticmethod
    def init(seed: int, hidden: int = 1024) -> "FPModel":
        rng = np.random.default_rng(seed)
        he = lambda a, b: (rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32)
        return FPModel({"W1": he(DIM, hidden), "b1": np.zeros(hidden), "W2": he(hidden, hidden), "b2": np.zeros(hidden),
                        "W3": (rng.standard_normal((hidden, NBITS)) * np.sqrt(1.0 / hidden)).astype(np.float32), "b3": np.zeros(NBITS)})

    def logits(self, X):
        """ReLU MLP over layers W1/b1 ... Wn/bn (n = 3 for exp22/exp23; any depth for HPC-trained weights)."""
        p = self.p
        n = sum(1 for k in p if k.startswith("W"))
        h = X
        for i in range(1, n):
            h = np.maximum(h @ p[f"W{i}"] + p[f"b{i}"], 0)
        return h @ p[f"W{n}"] + p[f"b{n}"]

    def predict(self, X) -> np.ndarray:
        return (1.0 / (1.0 + np.exp(-self.logits(X).astype(np.float64)))).astype(np.float64)

    def save(self, path):
        np.savez(path, **self.p)

    @staticmethod
    def load(path) -> "FPModel":
        z = np.load(path)
        return FPModel({k: z[k] for k in z.files})


def unpack(fp_bytes_rows: np.ndarray) -> np.ndarray:
    """(n, 256) uint8 packed (RDKit bit order, np.packbits) -> (n, 2048) float64 in {0,1}."""
    return np.unpackbits(fp_bytes_rows, axis=1).astype(np.float64)


def fp_features(p: np.ndarray, C: np.ndarray) -> np.ndarray:
    """(n, 3): fp_tani, fp_ll, pct_fptani for candidate fingerprints C (n, 2048) and query probabilities p (2048,)."""
    n = C.shape[0]
    if n == 0:
        return np.zeros((0, 3))
    pc_ = np.clip(p, 1e-4, 1 - 1e-4)
    inter = C @ p
    tani = inter / np.maximum(p.sum() + C.sum(axis=1) - inter, 1e-12)
    ll = (C @ (np.log(pc_) - np.log1p(-pc_)) + np.log1p(-pc_).sum()) / NBITS
    return np.column_stack([tani, ll, _pct(tani.tolist())])
