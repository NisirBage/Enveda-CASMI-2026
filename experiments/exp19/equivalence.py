"""exp19 (deployment, not science): equivalence of sub006's inference (casmi.learnrank on the fragment asset, exp18 model.json)
with exp18 (commit fe9ffb9) on its five evaluation sets.

Stages per query: (1) feature matrix equal to exp18's cached features (data/processed/exp18/features.pkl); (2) model ranks equal to
exp18's committed rank_model; (3) sub005 ranks (casmi.fragrank.rerank_lin) equal to exp18's committed rank_sub005; (4) per-set MRR
equal to results.json; (5) official scorer on the deployment rankings.
Usage:  python experiments/exp19/equivalence.py [--official]   -> experiments/exp19/equivalence.json
"""

from __future__ import annotations

import argparse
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
LAM = 1.5


def rr(r):
    return 1.0 / r if r and r <= 25 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true")
    args = ap.parse_args()
    from casmi.evaluation import official_mrr
    from casmi.fragrank import FragmentAsset, query_spectra, rerank_lin
    from casmi.learnrank import load_model, rerank_model
    from casmi.pipeline2 import Config
    from casmi.rerank_features import candidate_features
    from casmi.splits import load_query_set
    from run import query_table

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:6.1f}s] {s}", flush=True)
    os.chdir(ROOT)
    res18 = json.load(open("experiments/exp18/results.json"))
    committed = {}
    for r in csv.DictReader(open("experiments/exp18/per_molecule.csv", encoding="utf-8")):
        committed[(r["set"], r["scoring_ik14"])] = (int(r["rank_sub005"]) if r["rank_sub005"] else None,
                                                     int(r["rank_model"]) if r["rank_model"] else None)
    s18 = json.load(open("experiments/exp18/sets.json"))
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14"]).to_pydict()
    row_key = dict(zip(sm["row_id"], sm["scoring_ik14"]))
    del sm
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles"]).to_pydict()
    rep = dict(zip(mol["scoring_ik14"], mol["rep_smiles"]))
    S = {"E3_P050": ("data/processed/exp18/scored_E3_P050.pkl", s18["E3"]["query_rows"], {k: rep[k] for k in s18["E3"]["answers"]}),
         "E3_P070": ("data/processed/exp18/scored_E3_P070.pkl", s18["E3"]["query_rows"], {k: rep[k] for k in s18["E3"]["answers"]}),
         "E4": ("data/processed/exp18/scored_E4.pkl", s18["E4"]["query_rows"], {k: rep[k] for k in s18["E4"]["answers"]})}
    for g, p in (("np_class1", "data/processed/exp12/scored_np_class1.pkl"), ("e180_class1", "data/processed/exp12/scored_e180_class1.pkl")):
        q = load_query_set(g, "v5")
        S[g] = (p, q.queries["row_id"].to_pylist(), q.answers)
    feats = pickle.load(open("data/processed/exp18/features.pkl", "rb"))
    A = FragmentAsset("data/processed/fragments_v1")
    model = load_model("data/processed/submission_bundle_v6/rerank_model.json")
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okeys = {}
    for p in ("data/processed/exp12/official_keys.json", "data/processed/exp14/official_keys.json", "data/processed/exp15/official_keys.json",
              "data/processed/exp16/official_keys.json", "data/processed/exp16b/official_keys.json", "data/processed/exp18/official_keys.json"):
        if os.path.exists(p):
            okeys.update(json.load(open(p)))

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None

    out = {"reference_commit": "fe9ffb9", "sets": {}}
    for name, (path, rows, answers) in S.items():
        sc = pickle.load(open(path, "rb"))
        rs = sorted(rows)
        qt = query_table(np.array(rs, dtype=np.int64), {r: row_key[r] for r in rs})
        spectra = query_spectra(qt, Config())
        dep = rerank_model(sc, spectra, A, LAM, model)
        lin = rerank_lin(sc, spectra, A, LAM, 0.5)
        st = {"queries": len(sc), "features_equal": 0, "model_ranks_equal_committed": 0, "sub005_ranks_equal_committed": 0}
        for mid, d in sc.items():
            items, X = candidate_features(d, spectra.get(mid, []), A.masses, LAM)
            ri, rX = feats[name][mid]
            st["features_equal"] += bool(items == ri and np.array_equal(X, rX))
            st["model_ranks_equal_committed"] += rank(dep[mid], mid) == committed[(name, mid)][1]
            st["sub005_ranks_equal_committed"] += rank(lin[mid], mid) == committed[(name, mid)][0]
        mids = sorted(sc)
        st["mrr_deploy"] = float(np.array([rr(rank(dep[m], m)) for m in mids]).mean())
        st["mrr_exp18"] = res18["results"][name]["model"]
        if args.official:
            st["official_mrr_deploy"], _ = official_mrr({m: [x[2] for x in v] for m, v in dep.items()}, answers)
        out["sets"][name] = st
        log(f"{name}: " + json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in st.items()}))
    out["all_identical"] = all(s["features_equal"] == s["queries"] and s["model_ranks_equal_committed"] == s["queries"]
                               and s["sub005_ranks_equal_committed"] == s["queries"] and round(s["mrr_deploy"], 4) == s["mrr_exp18"]
                               for s in out["sets"].values())
    out["runtime_seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(HERE, "equivalence.json"), "w"), indent=2)
    log(f"all identical: {out['all_identical']}")


if __name__ == "__main__":
    main()
