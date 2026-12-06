"""exp29: contrastive spectrum-molecule joint embedding (JESTR-style), numpy inference only (RDKit-free).

Weights (npz, written by hpc/train_contrastive_torch.py):
  spectrum tower  S_W1..S_Wk, S_b1..S_bk (ReLU between, linear last; input casmi.fpmodel encoding, DIM 2918)
  molecule tower  M_W1..M_Wk, M_b1..M_bk (ReLU between, linear last; input Morgan-2048 bits as 0/1 floats)
  logit_scale     scalar (not needed for ranking)
Embeddings are L2-normalised. A query's embedding is the renormalised mean of its spectra's embeddings.
Features: c_cos = candidate embedding . query embedding; pct_ccos = rank percentile of c_cos within the query.
"""

from __future__ import annotations

import numpy as np

from casmi.fpmodel import FEATURES_FP
from casmi.rerank_features import _pct

FEATURES_CE = FEATURES_FP + ["c_cos", "pct_ccos"]


def _mlp(p: dict, prefix: str, X: np.ndarray) -> np.ndarray:
    n = sum(1 for k in p if k.startswith(prefix + "W"))
    h = np.asarray(X, np.float32)
    for i in range(1, n):
        h = np.maximum(h @ p[f"{prefix}W{i}"] + p[f"{prefix}b{i}"], 0)
    return h @ p[f"{prefix}W{n}"] + p[f"{prefix}b{n}"]


def _norm(E: np.ndarray) -> np.ndarray:
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)


class CEModel:
    def __init__(self, params: dict):
        self.p = {k: np.asarray(v, np.float32) for k, v in params.items()}

    @staticmethod
    def load(path: str) -> "CEModel":
        z = np.load(path)
        return CEModel({k: z[k] for k in z.files})

    def embed_spectra(self, X: np.ndarray) -> np.ndarray:
        return _norm(_mlp(self.p, "S_", X))

    def embed_molecules(self, bits: np.ndarray) -> np.ndarray:
        return _norm(_mlp(self.p, "M_", bits))

    def query(self, X: np.ndarray):
        """Query embedding from the encoded spectra X (n, DIM); None if there are none."""
        if X is None or len(X) == 0:
            return None
        q = self.embed_spectra(X).mean(axis=0)
        return q / max(float(np.linalg.norm(q)), 1e-12)


def ce_features(model: CEModel, q, C: np.ndarray) -> np.ndarray:
    """(n, 2): c_cos, pct_ccos for candidate fingerprints C (n, 2048 in {0,1}) and query embedding q."""
    n = C.shape[0]
    if n == 0:
        return np.zeros((0, 2))
    if q is None:
        return np.zeros((n, 2))
    c = (model.embed_molecules(C) @ q).astype(np.float64)
    return np.column_stack([c, _pct(c.tolist())])
