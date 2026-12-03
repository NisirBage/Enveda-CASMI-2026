"""sub007 inference (exp20 probe): training + COCONUT + PubChem (NP >= 1) candidates ranked by exp20's 12-feature pairwise model.
numpy + pyarrow only.

Per query molecule, exactly as experiments/exp20/run.py:
  candidate_features (training + COCONUT; fragments from the fragments_v1 asset) + pubchem_rows (PubChem candidates from
  pipeline2.score_external on the NP >= 1 table; fragments from the PubChem asset) -> combine_pc -> score = model.score ->
  order by (-score, ppm, hash); top 25, padded as pipeline2.merge.
"""

from __future__ import annotations

import json

import numpy as np

from casmi.pipeline2 import MAX_GUESSES, _h
from casmi.rerank_features import FEATURES_PC, PairwiseLogistic, candidate_features, combine_pc, pubchem_rows


def load_model_pc(path: str) -> PairwiseLogistic:
    d = json.load(open(path))
    if d["features"] != FEATURES_PC:
        raise ValueError("model features do not match casmi.rerank_features.FEATURES_PC")
    return PairwiseLogistic.from_dict(d)


def pubchem_smiles(external: dict) -> set:
    """SMILES of all PubChem candidates (to load only their fragments)."""
    return {smi for lst in external.values() for _, smi, _, _, _ in lst}


def rerank_model_pc(scored: dict, external: dict, spectra: dict, asset, pc_asset, lam: float, model: PairwiseLogistic,
                    seed: int = 20261116) -> dict:
    out = {}
    for mid, d in scored.items():
        sp = spectra.get(mid, [])
        items_b, X11 = candidate_features(d, sp, asset.masses, lam)
        items_p, R = pubchem_rows(external.get(mid, []), sp, pc_asset.masses, lam)
        items, X = combine_pc(items_b, X11, items_p, R)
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
