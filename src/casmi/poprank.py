"""sub011 inference (exp33 system): sub010's 16-feature ranking (casmi.cerank) followed by a PubChem documentation prior.

Per query molecule: score = z(sub010 score) + w * pop, z standardised over the query's candidates (population SD; zeros if SD = 0),
pop = ln(1 + PubChem substance records) + ln(1 + PubMed articles) from pool_popularity.csv of the public dataset
dmitriigluzdov/casmi26-pubchem-popularity-prior (column `pop`, keyed by stored InChIKey-14; maximum over rows of one key).
Training candidates are looked up through their stored InChIKey-14 variants (structure_map.parquet: scoring_ik14 -> inchikey14),
COCONUT candidates by their own InChIKey-14 identifier; no match gives pop = 0. numpy + pyarrow only.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pyarrow.parquet as pq

from casmi.cembed import ce_features
from casmi.fpmodel import fp_features
from casmi.fprank import _cand_fp
from casmi.pipeline2 import MAX_GUESSES, _h
from casmi.rerank_features import candidate_features


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def load_pop(csv_path: str, expected_sha256: str | None = None) -> dict:
    """{stored InChIKey-14: pop}, maximum over rows; refuses a file whose sha256 differs from expected_sha256."""
    import pyarrow.csv as pcsv
    if expected_sha256 is not None and file_sha256(csv_path) != expected_sha256:
        raise ValueError(f"{csv_path} differs from the evaluated popularity file")
    t = pcsv.read_csv(csv_path, convert_options=pcsv.ConvertOptions(include_columns=["inchikey14", "pop"],
                                                                     column_types={"inchikey14": "string"}))
    out = {}
    for k, v in zip(t["inchikey14"].to_pylist(), t["pop"].to_numpy(zero_copy_only=False).astype(float)):
        if k is not None and np.isfinite(v) and v > out.get(k, -1.0):
            out[k] = float(v)
    return out


def stored_keys(assets: str) -> dict:
    """{scoring_ik14: set of stored inchikey14} for the training structures."""
    t = pq.read_table(f"{assets}/structure_map.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    out = {}
    for k, i in zip(t["scoring_ik14"], t["inchikey14"]):
        out.setdefault(k, set()).add(i)
    return out


def candidate_pop(items, pop: dict, iks: dict) -> np.ndarray:
    out = np.zeros(len(items))
    for i, (_, _, kind, ident, _) in enumerate(items):
        if kind == "train":
            vs = [pop[k] for k in iks.get(ident, ()) if k in pop]
            if vs:
                out[i] = max(vs)
        else:
            out[i] = pop.get(ident, 0.0)
    return out


def zscore(s) -> np.ndarray:
    s = np.asarray(s, float)
    if len(s) == 0:
        return s
    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else np.zeros_like(s)


def rerank_ce_pop(scored: dict, spectra: dict, preds: dict, qemb: dict, asset, lam: float, model, cem, tfp: dict, cfp: dict,
                  pop: dict, iks: dict, w: float, seed: int = 20261116) -> dict:
    out = {}
    for mid, d in scored.items():
        items, X11 = candidate_features(d, spectra.get(mid, []), asset.masses, lam)
        if len(items):
            C = _cand_fp(items, tfp, cfp)
            pr = preds.get(mid)
            Xf = fp_features(pr, C) if pr is not None else np.zeros((len(items), 3))
            Xc = ce_features(cem, qemb.get(mid), C.astype(np.float32))
            s = zscore(model.score(np.column_stack([X11, Xf, Xc]))) + w * candidate_pop(items, pop, iks)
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
