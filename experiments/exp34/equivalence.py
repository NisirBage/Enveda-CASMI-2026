"""exp34 (deployment, not science): equivalence of sub011's inference (casmi.poprank.rerank_ce_pop on submission_bundle_v11 with
pool_popularity.csv) with exp33 on E10 P050, E10 P070, E9, np_class1 and e180_class1.

Per query: deployed reciprocal rank equals exp33's per_molecule.csv rr_pop; per-set MRR equals exp33 results.json. Also checks that the
bundle's stored-key map equals data/interim/structures.parquet, which exp33 used.
Usage:  .venv/Scripts/python experiments/exp34/equivalence.py   -> experiments/exp34/equivalence.json
"""

from __future__ import annotations

import csv
import json
import os
import pickle
import sys
import time

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "exp05"))
BUNDLE = "data/processed/submission_bundle_v11"
POPCSV = "data/external/pubchem_popularity/pool_popularity.csv"


def rr(r):
    return 1.0 / r if r and r <= 25 else 0.0


def main():
    os.chdir(ROOT)
    from casmi.evaluation import peak_memory_mb
    from casmi.fpmodel import FPModel, fp_features
    from casmi.cembed import CEModel, ce_features
    from casmi.cerank import load_model_ce, query_embeddings
    from casmi.poprank import load_pop, rerank_ce_pop, stored_keys
    from casmi.fprank import _cand_fp, candidate_fp_maps, predict_queries, query_fp_spectra
    from casmi.fragrank import FragmentAsset, query_spectra
    from casmi.pipeline2 import Config
    from casmi.rerank_features import candidate_features
    from casmi.splits import load_query_set
    from run import query_table

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:6.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    st = json.load(open(os.path.join(BUNDLE, "sub011_settings.json")))
    lam = st["lambda"]
    res33 = json.load(open("experiments/exp33/results.json"))["results"]["pop"]
    committed = {(r["set"], r["scoring_ik14"]): float(r["rr_pop"])
                 for r in csv.DictReader(open("experiments/exp33/per_molecule.csv", encoding="utf-8"))}
    s22 = json.load(open("experiments/exp22/sets.json"))
    s25 = json.load(open("experiments/exp25/sets.json"))
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14"]).to_pydict()
    row_key = dict(zip(sm["row_id"], sm["scoring_ik14"]))
    del sm
    S = {"E10_P050": ("data/processed/exp25/scored_E10_P050.pkl", s25["E10"]["query_rows"]),
         "E10_P070": ("data/processed/exp25/scored_E10_P070.pkl", s25["E10"]["query_rows"]),
         "E9": ("data/processed/exp22/scored_E9.pkl", s22["E9"]["query_rows"])}
    for g, p in (("np_class1", "data/processed/exp12/scored_np_class1.pkl"), ("e180_class1", "data/processed/exp12/scored_e180_class1.pkl")):
        q = load_query_set(g, "v5")
        S[g] = (p, q.queries["row_id"].to_pylist())
        row_key.update(zip(q.queries["row_id"].to_pylist(), q.queries["scoring_ik14"].to_pylist()))
    A = FragmentAsset(BUNDLE)
    model = load_model_ce(os.path.join(BUNDLE, st["model"]))
    cem = CEModel.load(os.path.join(BUNDLE, st["ce_model"]))
    fpm = FPModel.load(os.path.join(BUNDLE, st["fp_model"]))
    tfp, cfp = candidate_fp_maps(BUNDLE)
    pop = load_pop(POPCSV, st["pop_sha256"])
    iks = stored_keys(BUNDLE)
    stt = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks_ref = {}
    for k, i in zip(stt["scoring_ik14"], stt["inchikey14"]):
        iks_ref.setdefault(k, set()).add(i)
    del stt
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okeys = json.load(open("data/processed/exp25/official_keys.json"))
    for p in ("data/processed/exp29/official_keys.json", "data/processed/exp32/official_keys.json", "data/processed/exp33/official_keys.json"):
        okeys.update(json.load(open(p)))
    log("assets loaded")

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None

    out = {"reference": "exp33 (results.json, per_molecule.csv)", "bundle_settings": st, "stored_key_map_equal": iks == iks_ref,
           "pop_keys": len(pop), "sets": {}}
    for name, (path, rows) in S.items():
        sc = pickle.load(open(path, "rb"))
        rs = sorted(rows)
        qt = query_table(np.array(rs, dtype=np.int64), {r: row_key[r] for r in rs})
        spectra = query_spectra(qt, Config())
        tp = time.time()
        fps = query_fp_spectra(qt, Config())
        preds = predict_queries(fpm, fps)
        qemb = query_embeddings(cem, fps)
        t_pred = time.time() - tp
        dep = rerank_ce_pop(sc, spectra, preds, qemb, A, lam, model, cem, tfp, cfp, pop, iks, st["pop_weight"])
        s = {"queries": len(sc), "rr_equal_exp33": 0, "fp_predict_seconds": round(t_pred, 1)}
        for mid in sc:
            s["rr_equal_exp33"] += rr(rank(dep[mid], mid)) == committed[(name, mid)]
        mids = sorted(sc)
        s["mrr_deploy"] = float(np.array([rr(rank(dep[m], m)) for m in mids]).mean())
        s["mrr_exp33"] = res33[name]["pop"]
        out["sets"][name] = s
        log(f"{name}: " + json.dumps(s))
    out["ranks_identical"] = all(s["rr_equal_exp33"] == s["queries"] and abs(s["mrr_deploy"] - s["mrr_exp33"]) < 1e-12 for s in out["sets"].values())
    out["runtime_seconds"] = round(time.time() - t0, 1)
    out["peak_memory_mb"] = round(peak_memory_mb(), 1)
    json.dump(out, open(os.path.join(HERE, "equivalence.json"), "w"), indent=2)
    log(f"ranks identical: {out['ranks_identical']}; stored-key map equal: {out['stored_key_map_equal']}")


if __name__ == "__main__":
    main()
