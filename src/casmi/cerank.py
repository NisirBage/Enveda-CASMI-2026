"""sub010 inference (exp29 system): sub009's 14 features (sub006's 11 + 3 from the exp25 V3_deep fingerprint MLP) plus 2 from the
exp29 contrastive spectrum-molecule embedding, scored by exp29's 16-feature pairwise model. numpy + pyarrow only.

Per query molecule, in addition to casmi.fprank:
- query embedding = renormalised mean over its rows with a non-empty cleaned spectrum of CEModel.embed_spectra (encode_spectra input);
- candidate embeddings from the same candidate fingerprints as casmi.fprank;
- features: candidate_features (11) + fp_features (3) + ce_features (2); zeros for the model features if the query has no spectrum.
"""

from __future__ import annotations

import json

import numpy as np

from casmi.cembed import FEATURES_CE, CEModel, ce_features
from casmi.fpmodel import encode_spectra, fp_features
from casmi.fprank import _cand_fp
from casmi.pipeline2 import MAX_GUESSES, _h
from casmi.rerank_features import PairwiseLogistic, candidate_features


def load_model_ce(path: str) -> PairwiseLogistic:
    d = json.load(open(path))
    if d.get("features") != FEATURES_CE:
        raise ValueError("model features do not match casmi.cembed.FEATURES_CE")
    return PairwiseLogistic.from_dict(d)


def query_embeddings(cem: CEModel, fp_spectra: dict) -> dict:
    return {mid: (cem.query(encode_spectra(s)) if s else None) for mid, s in fp_spectra.items()}


def rerank_ce(scored: dict, spectra: dict, preds: dict, qemb: dict, asset, lam: float, model: PairwiseLogistic, cem: CEModel,
              tfp: dict, cfp: dict, seed: int = 20261116) -> dict:
    out = {}
    for mid, d in scored.items():
        items, X11 = candidate_features(d, spectra.get(mid, []), asset.masses, lam)
        if len(items):
            C = _cand_fp(items, tfp, cfp)
            pr = preds.get(mid)
            Xf = fp_features(pr, C) if pr is not None else np.zeros((len(items), 3))
            Xc = ce_features(cem, qemb.get(mid), C.astype(np.float32))
            s = model.score(np.column_stack([X11, Xf, Xc]))
        else:
            s = np.zeros(0)
        order = sorted(range(len(items)), key=lambda i: (-s[i], items[i][1], _h(items[i][3], seed)))
        ranked = [(items[i][2], items[i][3], items[i][4]) for i in order[:MAX_GUESSES]]
        have = {x[1] for x in ranked}
        for k, smi in d["pad"]:
            if len(ranked) >= MAX_GUESSES:
                break
            if k not in have:
                have.add(k)
                ranked.append(("train", k, smi))
        out[mid] = ranked
    return out
