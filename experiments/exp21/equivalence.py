"""exp21 (deployment, not science): equivalence of sub007's inference (casmi.pcrank on submission_bundle_v7: PubChem table, fragment
assets, exp20 model) with exp20 on its seven evaluation sets.

Stages per query: (1) PubChem candidates from the bundle equal exp20's cached score_external output; (2) items and 12-feature matrix
equal exp20's cached features; (3) deployed ranks equal exp20's committed rank_model (per_molecule.csv); (4) per-set MRR equals
results.json; (5) optional official scorer on the deployment rankings.
Usage:  .venv/Scripts/python experiments/exp21/equivalence.py [--official]   -> experiments/exp21/equivalence.json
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
BUNDLE = "data/processed/submission_bundle_v7"


def rr(r):
    return 1.0 / r if r and r <= 25 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    from casmi.evaluation import official_mrr, peak_memory_mb
    from casmi.fragrank import FragmentAsset, query_spectra
    from casmi.pcrank import load_model_pc, pubchem_smiles, rerank_model_pc
    from casmi.pipeline2 import Config, load_external, score_external
    from casmi.rerank_features import candidate_features, combine_pc, pubchem_rows
    from casmi.splits import load_query_set
    from run import query_table

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:6.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    st = json.load(open(os.path.join(BUNDLE, "sub007_settings.json")))
    lam = st["lambda"]
    res20 = json.load(open("experiments/exp20/results.json"))
    committed = {}
    for r in csv.DictReader(open("experiments/exp20/per_molecule.csv", encoding="utf-8")):
        committed[(r["set"], r["scoring_ik14"])] = int(r["rank_model"]) if r["rank_model"] else None
    s20 = json.load(open("experiments/exp20/sets.json"))
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14"]).to_pydict()
    row_key = dict(zip(sm["row_id"], sm["scoring_ik14"]))
    del sm
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles"]).to_pydict()
    rep = dict(zip(mol["scoring_ik14"], mol["rep_smiles"]))
    del mol
    S = {}
    for n, sname in (("E5_P050", "E5"), ("E5_P070", "E5"), ("E6_P050", "E6"), ("E6_P070", "E6"), ("E7", "E7")):
        S[n] = (f"data/processed/exp20/scored_{n}.pkl", s20[sname]["query_rows"], {k: rep[k] for k in s20[sname]["answers"]})
    for g, p in (("np_class1", "data/processed/exp12/scored_np_class1.pkl"), ("e180_class1", "data/processed/exp12/scored_e180_class1.pkl")):
        q = load_query_set(g, "v5")
        S[g] = (p, q.queries["row_id"].to_pylist(), q.answers)
        row_key.update(zip(q.queries["row_id"].to_pylist(), q.queries["scoring_ik14"].to_pylist()))

    ext = load_external(os.path.join(BUNDLE, st["pubchem"]))
    scored_all = {n: pickle.load(open(p, "rb")) for n, (p, _, _) in S.items()}
    external = {n: score_external(sc, **ext) for n, sc in scored_all.items()}
    del ext
    log("PubChem candidates scored from the bundle")
    need = set().union(*(pubchem_smiles(e) for e in external.values()))
    A = FragmentAsset(BUNDLE)
    PA = FragmentAsset(BUNDLE, prefix=st["pubchem_fragments_prefix"], only=need)
    model = load_model_pc(os.path.join(BUNDLE, st["model"]))
    log(f"assets loaded ({len(PA.row):,} PubChem structures)")
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okeys = json.load(open("data/processed/exp20/official_keys.json"))

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None

    out = {"reference": "exp20 (results.json, per_molecule.csv, data/processed/exp20 caches)", "bundle_settings": st, "sets": {}}
    for name, (path, rows, answers) in S.items():
        sc = scored_all[name]
        rs = sorted(rows)
        qt = query_table(np.array(rs, dtype=np.int64), {r: row_key[r] for r in rs})
        spectra = query_spectra(qt, Config())
        dep = rerank_model_pc(sc, external[name], spectra, A, PA, lam, model)
        ref_ext = pickle.load(open(f"data/processed/exp20/pubchem_{name}.pkl", "rb"))
        ref_feat = pickle.load(open(f"data/processed/exp20/features_{name}.pkl", "rb"))
        s = {"queries": len(sc), "pubchem_candidates_equal": 0, "features_equal": 0, "ranks_equal_committed": 0}
        for mid, d in sc.items():
            s["pubchem_candidates_equal"] += external[name].get(mid, []) == ref_ext.get(mid, [])
            sp = spectra.get(mid, [])
            ib, X11 = candidate_features(d, sp, A.masses, lam)
            ip, R = pubchem_rows(external[name].get(mid, []), sp, PA.masses, lam)
            items, X = combine_pc(ib, X11, ip, R)
            ri, rX = ref_feat[mid][0], ref_feat[mid][1]
            s["features_equal"] += bool(items == ri and np.array_equal(X, rX))
            s["ranks_equal_committed"] += rank(dep[mid], mid) == committed[(name, mid)]
        mids = sorted(sc)
        s["mrr_deploy"] = float(np.array([rr(rank(dep[m], m)) for m in mids]).mean())
        s["mrr_exp20"] = res20["results"][name]["model"]
        if args.official:
            s["official_mrr_deploy"], _ = official_mrr({m: [x[2] for x in v] for m, v in dep.items()}, answers)
        out["sets"][name] = s
        log(f"{name}: " + json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()}))
    out["all_identical"] = all(s["pubchem_candidates_equal"] == s["queries"] and s["features_equal"] == s["queries"]
                               and s["ranks_equal_committed"] == s["queries"] and round(s["mrr_deploy"], 4) == s["mrr_exp20"]
                               for s in out["sets"].values())
    out["runtime_seconds"] = round(time.time() - t0, 1)
    out["peak_memory_mb"] = round(peak_memory_mb(), 1)
    json.dump(out, open(os.path.join(HERE, "equivalence.json"), "w"), indent=2)
    log(f"all identical: {out['all_identical']}")


if __name__ == "__main__":
    main()
