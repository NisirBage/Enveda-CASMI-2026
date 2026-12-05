"""sub008 inference (exp22/exp23 system): sub006's 11 features plus 3 fingerprint-model features, scored by exp23's 14-feature pairwise
model. numpy + pyarrow only.

Per query molecule:
- predicted bit probabilities p = mean over its test rows with a non-empty cleaned spectrum of FPModel.predict, encoded with
  casmi.fpmodel.encode_spectra. Rows are in table order and in one call, as experiments/exp22/run.py did per query.
- candidate fingerprints: training candidates from structure_map.parquet (by normalized_smiles), COCONUT from coconut.parquet
  (by smiles).
- features: candidate_features (11) + fp_features (3), or zeros if the query has no non-empty spectrum.
- ranking by (-score, |ppm|, hash), top 25, padded as pipeline2.merge (as casmi.learnrank.rerank_model).
"""

from __future__ import annotations

import json

import numpy as np
import pyarrow.parquet as pq

from casmi.fpmodel import FEATURES_FP, FPModel, encode_spectra, fp_features
from casmi.pipeline2 import MAX_GUESSES, _fp_matrix, _h
from casmi.rerank_features import PairwiseLogistic, candidate_features


def load_model_fp(path: str) -> PairwiseLogistic:
    d = json.load(open(path))
    if d.get("features") != FEATURES_FP:
        raise ValueError("model features do not match casmi.fpmodel.FEATURES_FP")
    return PairwiseLogistic.from_dict(d)


def query_fp_spectra(test, cfg) -> dict:
    """{molecule_id: [(mz, intensity, precursor_mz, mode, adduct), ...]} in table order, cleaned as pipeline2; empty spectra dropped."""
    from casmi.spectra import clean_spectrum
    out = {}
    for mid, mzs, its, pmz, md, ad in zip(test["molecule_id"].to_pylist(), test["ms2_mzs"].to_pylist(),
                                           test["ms2_normalized_intensities"].to_pylist(), test["precursor_mz"].to_pylist(),
                                           test["ionization_mode"].to_pylist(), test["adduct"].to_pylist()):
        mz, it = clean_spectrum(mzs or [], its or [], pmz, min_rel_intensity=cfg.min_rel_intensity, max_peaks=cfg.max_peaks,
                                precursor_margin=cfg.precursor_margin)
        lst = out.setdefault(mid, [])
        if len(mz):
            lst.append((mz, it, pmz, md, ad))
    return out


def predict_queries(fpm: FPModel, fp_spectra: dict) -> dict:
    return {mid: (fpm.predict(encode_spectra(s)).mean(axis=0) if s else None) for mid, s in fp_spectra.items()}


def candidate_fp_maps(assets: str) -> tuple[dict, dict]:
    smap = pq.read_table(f"{assets}/structure_map.parquet", columns=["normalized_smiles", "fp"])
    tfp = dict(zip(smap["normalized_smiles"].to_pylist(), _fp_matrix(smap["fp"])))
    del smap
    coc = pq.read_table(f"{assets}/coconut.parquet", columns=["smiles", "fp"])
    cfp = dict(zip(coc["smiles"].to_pylist(), _fp_matrix(coc["fp"])))
    return tfp, cfp


def _cand_fp(items, tfp, cfp) -> np.ndarray:
    out = np.zeros((len(items), 256), np.uint8)
    for i, (_, _, kind, _, smi) in enumerate(items):
        v = (tfp if kind == "train" else cfp).get(smi)
        if v is not None:
            out[i] = v
    return np.unpackbits(out, axis=1).astype(np.float64)


def rerank_fp(scored: dict, spectra: dict, preds: dict, asset, lam: float, model: PairwiseLogistic, tfp: dict, cfp: dict,
              seed: int = 20261116) -> dict:
    out = {}
    for mid, d in scored.items():
        items, X11 = candidate_features(d, spectra.get(mid, []), asset.masses, lam)
        if len(items):
            pr = preds.get(mid)
            Xf = fp_features(pr, _cand_fp(items, tfp, cfp)) if pr is not None else np.zeros((len(items), 3))
            s = model.score(np.column_stack([X11, Xf]))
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
