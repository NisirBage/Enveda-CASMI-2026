"""sub006 inference: exp18's learned pairwise reranker over sub002's candidates (numpy + pyarrow only).

For each query molecule: casmi.rerank_features.candidate_features (fragments from casmi.fragrank.FragmentAsset; spectra cleaned by
casmi.fragrank.query_spectra) -> score = PairwiseLogistic.score (coefficients from exp18's model.json) -> order by
(-score, |ppm|, hash) exactly as experiments/exp18/run.py ranked_list; top 25, padded as pipeline2.merge.
"""

from __future__ import annotations

import json

import numpy as np

from casmi.pipeline2 import MAX_GUESSES, _h
from casmi.rerank_features import FEATURES, PairwiseLogistic, candidate_features


def load_model(path: str) -> PairwiseLogistic:
    d = json.load(open(path))
    if d["features"] != FEATURES:
        raise ValueError("model features do not match casmi.rerank_features.FEATURES")
    return PairwiseLogistic.from_dict(d)


def rerank_model(scored: dict, spectra: dict, asset, lam: float, model: PairwiseLogistic, seed: int = 20261116) -> dict:
    out = {}
    for mid, d in scored.items():
        items, X = candidate_features(d, spectra.get(mid, []), asset.masses, lam)
        s = model.score(X) if len(X) else np.zeros(0)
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
