"""sub012 inference (exp35 system): training + COCONUT + PubChem (NP >= 1) candidates, ranked by exp35's 17-feature pairwise model
(sub010's 16 features with the V3c / C1c models, plus is_pubchem), then z(score) + w * pop. numpy + pyarrow only.

Per query molecule, exactly as experiments/exp35/run.py:
  candidate_features (training + COCONUT) + pubchem_rows (PubChem candidates from pipeline2.score_external on the NP >= 1 table;
  fragments from the PubChem fragment asset) -> combine_pc (12 columns: 11 fragment features + is_pubchem);
  candidate fingerprints (training: structure_map, COCONUT: coconut.parquet, PubChem: pubchem_np1 fp) -> fp_features (3) and
  ce_features (2) over all candidates of the query; X17 = [11, 3, 2, is_pubchem];
  score = zscore(model.score(X17)) + w * pop, pop: training and COCONUT candidates from pool_popularity.csv (casmi.poprank),
  PubChem candidates from pc_pop (aligned to pubchem_np1 rows; maximum over rows of one key); order by (-score, ppm, hash);
  top 25, padded as pipeline2.merge.
"""

from __future__ import annotations

import json

import numpy as np

from casmi.cembed import FEATURES_CE, ce_features
from casmi.fpmodel import fp_features
from casmi.pipeline2 import MAX_GUESSES, _h
from casmi.poprank import candidate_pop, zscore
from casmi.rerank_features import PairwiseLogistic, candidate_features, combine_pc, pubchem_rows

FEATURES_PCPOP = FEATURES_CE + ["is_pubchem"]


def load_model_pcpop(path: str) -> PairwiseLogistic:
    d = json.load(open(path))
    if d.get("features") != FEATURES_PCPOP:
        raise ValueError("model features do not match casmi.pcpoprank.FEATURES_PCPOP")
    return PairwiseLogistic.from_dict(d)


def pubchem_maps(ext: dict, pc_pop: np.ndarray, needed: set) -> tuple[dict, dict]:
    """({smiles: packed fp} for the needed PubChem SMILES, {fast key: pop}) from load_external's arrays and pc_pop (same row order)."""
    smiles = ext["ext_smiles"].to_pylist()
    fast = ext["ext_fast"].to_pylist()
    if len(pc_pop) != len(smiles):
        raise ValueError("pc_pop is not aligned to the PubChem table")
    pfp = {s: ext["ext_fp"][i] for i, s in enumerate(smiles) if s in needed}
    pop = {}
    for k, v in zip(fast, pc_pop.tolist()):
        if v > pop.get(k, -1.0):
            pop[k] = float(v)
    return pfp, pop


def _bits(items, tfp: dict, cfp: dict, pfp: dict) -> np.ndarray:
    out = np.zeros((len(items), 256), np.uint8)
    for i, (_, _, kind, _, smi) in enumerate(items):
        v = (tfp if kind == "train" else cfp if kind == "coconut" else pfp).get(smi)
        if v is not None:
            out[i] = v
    return np.unpackbits(out, axis=1)


def rerank_pc_pop(scored: dict, external: dict, spectra: dict, preds: dict, qemb: dict, asset, pc_asset, lam: float,
                  model: PairwiseLogistic, cem, tfp: dict, cfp: dict, pfp: dict, pop: dict, iks: dict, pc_pop: dict, w: float,
                  seed: int = 20261116) -> dict:
    out = {}
    for mid, d in scored.items():
        sp = spectra.get(mid, [])
        items_b, X11 = candidate_features(d, sp, asset.masses, lam)
        items_p, R = pubchem_rows(external.get(mid, []), sp, pc_asset.masses, lam)
        items, X12 = combine_pc(items_b, X11, items_p, R)
        if len(items):
            B = _bits(items, tfp, cfp, pfp)
            pr = preds.get(mid)
            Xf = fp_features(pr, B.astype(np.float64)) if pr is not None else np.zeros((len(items), 3))
            Xc = ce_features(cem, qemb.get(mid), B.astype(np.float32))
            X = np.column_stack([np.asarray(X12, float)[:, :11], Xf, Xc, np.asarray(X12, float)[:, 11]])
            pv = np.zeros(len(items))
            nb = len(items_b)
            if nb:
                pv[:nb] = candidate_pop(items_b, pop, iks)
            for i in range(nb, len(items)):
                pv[i] = pc_pop.get(items[i][3], 0.0)
            s = zscore(model.score(X)) + w * pv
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
