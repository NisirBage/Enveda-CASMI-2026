"""exp24 (deployment, not science): equivalence of sub008's inference (casmi.fprank on submission_bundle_v8: fingerprint MLP, fragment
assets, exp23 14-feature model) with exp23 on its five evaluation sets.

Per query: (1) predicted fingerprint probabilities equal exp23's cached fp_pred; (2) items and 14-feature matrix equal exp23's cached
features; (3) deployed ranks equal exp23's per_molecule.csv rank_model; (4) per-set MRR equals results.json.
Usage:  .venv/Scripts/python experiments/exp24/equivalence.py   -> experiments/exp24/equivalence.json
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
BUNDLE = "data/processed/submission_bundle_v8"


def rr(r):
    return 1.0 / r if r and r <= 25 else 0.0


def main():
    os.chdir(ROOT)
    from casmi.evaluation import peak_memory_mb
    from casmi.fpmodel import FPModel
    from casmi.fprank import candidate_fp_maps, load_model_fp, predict_queries, query_fp_spectra, rerank_fp
    from casmi.fragrank import FragmentAsset, query_spectra
    from casmi.pipeline2 import Config
    from casmi.splits import load_query_set
    from run import query_table

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:6.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    st = json.load(open(os.path.join(BUNDLE, "sub008_settings.json")))
    lam = st["lambda"]
    res23 = json.load(open("experiments/exp23/results.json"))
    committed = {(r["set"], r["scoring_ik14"]): (int(r["rank_model"]) if r["rank_model"] else None)
                 for r in csv.DictReader(open("experiments/exp23/per_molecule.csv", encoding="utf-8"))}
    s22 = json.load(open("experiments/exp22/sets.json"))
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14"]).to_pydict()
    row_key = dict(zip(sm["row_id"], sm["scoring_ik14"]))
    del sm
    S = {"E8_P050": ("data/processed/exp22/scored_E8_P050.pkl", s22["E8"]["query_rows"]),
         "E8_P070": ("data/processed/exp22/scored_E8_P070.pkl", s22["E8"]["query_rows"]),
         "E9": ("data/processed/exp22/scored_E9.pkl", s22["E9"]["query_rows"])}
    for g, p in (("np_class1", "data/processed/exp12/scored_np_class1.pkl"), ("e180_class1", "data/processed/exp12/scored_e180_class1.pkl")):
        q = load_query_set(g, "v5")
        S[g] = (p, q.queries["row_id"].to_pylist())
        row_key.update(zip(q.queries["row_id"].to_pylist(), q.queries["scoring_ik14"].to_pylist()))
    A = FragmentAsset(BUNDLE)
    model = load_model_fp(os.path.join(BUNDLE, st["model"]))
    fpm = FPModel.load(os.path.join(BUNDLE, st["fp_model"]))
    tfp, cfp = candidate_fp_maps(BUNDLE)
    ref_pred = pickle.load(open("data/processed/exp23/fp_pred.pkl", "rb"))
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okeys = json.load(open("data/processed/exp23/official_keys.json"))
    log("assets loaded")

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None

    out = {"reference": "exp23 (results.json, per_molecule.csv, data/processed/exp23 caches)", "bundle_settings": st, "sets": {}}
    for name, (path, rows) in S.items():
        sc = pickle.load(open(path, "rb"))
        rs = sorted(rows)
        qt = query_table(np.array(rs, dtype=np.int64), {r: row_key[r] for r in rs})
        spectra = query_spectra(qt, Config())
        preds = predict_queries(fpm, query_fp_spectra(qt, Config()))
        dep = rerank_fp(sc, spectra, preds, A, lam, model, tfp, cfp)
        ref_feat = pickle.load(open(f"data/processed/exp23/features_{name}.pkl", "rb"))
        s = {"queries": len(sc), "fp_pred_equal": 0, "fp_pred_max_abs_diff": 0.0, "features_equal": 0, "ranks_equal_committed": 0}
        from casmi.fprank import _cand_fp
        from casmi.fpmodel import fp_features
        from casmi.rerank_features import candidate_features
        for mid, d in sc.items():
            a, b = preds.get(mid), ref_pred[name].get(mid)
            if a is None or b is None:
                s["fp_pred_equal"] += a is None and b is None
            else:
                s["fp_pred_equal"] += bool(np.array_equal(a, b))
                s["fp_pred_max_abs_diff"] = max(s["fp_pred_max_abs_diff"], float(np.abs(a - b).max()))
            items, X11 = candidate_features(d, spectra.get(mid, []), A.masses, lam)
            Xf = fp_features(a, _cand_fp(items, tfp, cfp)) if (a is not None and len(items)) else np.zeros((len(items), 3))
            X = np.column_stack([X11, Xf]) if len(items) else np.zeros((0, 14))
            ri, rX = ref_feat[mid][0], ref_feat[mid][1]
            s["features_equal"] += bool(items == ri and np.array_equal(X, rX))
            s["ranks_equal_committed"] += rank(dep[mid], mid) == committed[(name, mid)]
        mids = sorted(sc)
        s["mrr_deploy"] = float(np.array([rr(rank(dep[m], m)) for m in mids]).mean())
        s["mrr_exp23"] = res23["results"][name]["model"]
        out["sets"][name] = s
        log(f"{name}: " + json.dumps(s))
    out["all_identical"] = all(s["fp_pred_equal"] == s["queries"] and s["features_equal"] == s["queries"]
                               and s["ranks_equal_committed"] == s["queries"] and round(s["mrr_deploy"], 4) == s["mrr_exp23"]
                               for s in out["sets"].values())
    out["runtime_seconds"] = round(time.time() - t0, 1)
    out["peak_memory_mb"] = round(peak_memory_mb(), 1)
    json.dump(out, open(os.path.join(HERE, "equivalence.json"), "w"), indent=2)
    log(f"all identical: {out['all_identical']}")


if __name__ == "__main__":
    main()
