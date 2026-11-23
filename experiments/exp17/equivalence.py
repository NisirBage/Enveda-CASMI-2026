"""exp17 (deployment, not science): equivalence of sub005's precomputed-fragment reranker with exp16b (commit dcba7bd), rule LIN_0.5.

Reference = exp16/exp16b fragment caches (data/processed/exp16{,b}/fragments.pkl), the exp16b scored caches, and exp16b's committed
per_molecule.csv. Deployment = casmi.fragrank on data/processed/fragments_v1, with query spectra cleaned by casmi.fragrank.query_spectra
in sorted row order (the order a submission's test table has).
Stages, per set and query: (1) fragment arrays of every candidate equal; (2) fragment-explanation scores equal (exactly, and within 1e-12);
(3) top-25 lists of rerank_lin equal to exp16b's ranking recomputed with the reference fragments; (4) answer ranks equal to exp16b's
committed ranks (LIN_0.5 and R0); (5) per-set MRR equal to results.json; (6) b = 0 equals pipeline2.merge (sub002); (7) official scorer.
Usage:  python experiments/exp17/equivalence.py [--official]   -> experiments/exp17/equivalence.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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
B, LAM, SEED = 0.5, 1.5, 20261116


def rr(r):
    return 1.0 / r if r and r <= 25 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true")
    args = ap.parse_args()
    from casmi.evaluation import official_mrr
    from casmi.fragments import explanation_score
    from casmi.fragrank import FragmentAsset, query_spectra, rerank_lin
    from casmi.pipeline2 import MAX_GUESSES, Config, _h, merge
    from casmi.splits import load_query_set
    from run import query_table

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:6.1f}s] {s}", flush=True)
    os.chdir(ROOT)
    res16b = json.load(open("experiments/exp16b/results.json"))
    sel = res16b["selected_rule"]
    assert sel == "LIN_0.5", sel
    committed = {}
    for r in csv.DictReader(open("experiments/exp16b/per_molecule.csv", encoding="utf-8")):
        committed[(r["set"], r["scoring_ik14"])] = {k: (int(r[f"rank_{k}"]) if r[f"rank_{k}"] else None) for k in ("R0", "LIN_0.5")}
    sets_json = json.load(open("experiments/exp16b/sets.json"))
    t16 = json.load(open("experiments/exp16/tuning_set.json"))
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14"]).to_pydict()
    row_key = dict(zip(sm["row_id"], sm["scoring_ik14"]))
    del sm
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles"]).to_pydict()
    rep = dict(zip(mol["scoring_ik14"], mol["rep_smiles"]))
    qA = load_query_set("np_class1", "v5")
    S = {"T_P050": ("data/processed/exp16/scored_T_P050.pkl", t16["query_rows"], {k: rep[k] for k in t16["answers"]}),
         "G1": ("data/processed/exp16b/scored_G1.pkl", sets_json["G1"]["query_rows"], {k: rep[k] for k in sets_json["G1"]["answers"]}),
         "E1": ("data/processed/exp16b/scored_E1.pkl", sets_json["E1"]["query_rows"], {k: rep[k] for k in sets_json["E1"]["answers"]}),
         "E2_P050": ("data/processed/exp16b/scored_E2_P050.pkl", sets_json["E2"]["query_rows"], {k: rep[k] for k in sets_json["E2"]["answers"]}),
         "E2_P070": ("data/processed/exp16b/scored_E2_P070.pkl", sets_json["E2"]["query_rows"], {k: rep[k] for k in sets_json["E2"]["answers"]}),
         "A_P050": ("data/processed/exp15/scored_A_np_P050.pkl", qA.queries["row_id"].to_pylist(), qA.answers),
         "A_P070": ("data/processed/exp15/scored_A_np_P070.pkl", qA.queries["row_id"].to_pylist(), qA.answers)}
    for g, p in (("np_class1", "data/processed/exp12/scored_np_class1.pkl"), ("e180_class1", "data/processed/exp12/scored_e180_class1.pkl")):
        q = load_query_set(g, "v5")
        S[g] = (p, q.queries["row_id"].to_pylist(), q.answers)

    ref_frags = pickle.load(open("data/processed/exp16/fragments.pkl", "rb"))
    ref_frags.update(pickle.load(open("data/processed/exp16b/fragments.pkl", "rb")))
    A = FragmentAsset("data/processed/fragments_v1")
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okeys = {}
    for p in ("data/processed/exp12/official_keys.json", "data/processed/exp14/official_keys.json", "data/processed/exp15/official_keys.json",
              "data/processed/exp16/official_keys.json", "data/processed/exp16b/official_keys.json"):
        if os.path.exists(p):
            okeys.update(json.load(open(p)))

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None

    out = {"reference_commit": "dcba7bd", "rule": sel, "sets": {}}
    for name, (path, rows, answers) in S.items():
        sc = pickle.load(open(path, "rb"))
        rows_sorted = sorted(rows)
        mol_of = {r: row_key[r] for r in rows_sorted}
        qt = query_table(np.array(rows_sorted, dtype=np.int64), mol_of)
        spectra = query_spectra(qt, Config())
        st = {k: 0 for k in ("queries", "candidates", "fragment_arrays_equal", "fragment_scores_exact", "fragment_scores_within_1e-12",
                             "top25_equal_reference", "ranks_equal_committed_LIN", "ranks_equal_committed_R0", "b0_equals_merge")}
        dep = rerank_lin(sc, spectra, A, LAM, B)
        b0 = rerank_lin(sc, spectra, A, LAM, 0.0)
        m0 = merge(sc, LAM)
        for mid, d in sc.items():
            st["queries"] += 1
            items = [(s1, ppm, _h(k, SEED), "train", k, smi) for k, smi, s1, ppm in d["train"]]
            items += [(LAM * s2, ppm, _h(f, SEED), "coconut", f, smi) for f, smi, s2, ppm in d["coconut"]]
            qs = spectra.get(mid, [])
            fs_ref, fs_dep = [], []
            for x in items:
                st["candidates"] += 1
                fr, fd = ref_frags[x[5]], A.masses(x[5])
                st["fragment_arrays_equal"] += bool(np.array_equal(fr, fd))
                fs_ref.append(float(np.mean([explanation_score(mz, it, fr, md) for mz, it, md in qs])) if qs else 0.0)
                fs_dep.append(float(np.mean([explanation_score(mz, it, fd, md) for mz, it, md in qs])) if qs else 0.0)
            st["fragment_scores_exact"] += sum(a == b for a, b in zip(fs_ref, fs_dep))
            st["fragment_scores_within_1e-12"] += sum(abs(a - b) <= 1e-12 for a, b in zip(fs_ref, fs_dep))
            comb = [x[0] + B * f for x, f in zip(items, fs_ref)]
            order = sorted(range(len(items)), key=lambda i: (-comb[i], items[i][1], items[i][2]))
            ref = [(items[i][3], items[i][4], items[i][5]) for i in order[:MAX_GUESSES]]
            have = {x[1] for x in ref}
            for k, smi in d["pad"]:
                if len(ref) >= MAX_GUESSES:
                    break
                if k not in have:
                    have.add(k)
                    ref.append(("train", k, smi))
            st["top25_equal_reference"] += ref == dep[mid]
            st["ranks_equal_committed_LIN"] += rank(dep[mid], mid) == committed[(name, mid)]["LIN_0.5"]
            st["ranks_equal_committed_R0"] += rank(m0[mid], mid) == committed[(name, mid)]["R0"]
            st["b0_equals_merge"] += b0[mid] == m0[mid]
        mids = sorted(sc)
        st["mrr_deploy"] = float(np.array([rr(rank(dep[m], m)) for m in mids]).mean())
        st["mrr_exp16b"] = res16b["results"][name]["LIN_0.5"]["mrr"]
        if args.official:
            st["official_mrr_deploy"], _ = official_mrr({m: [x[2] for x in v] for m, v in dep.items()}, answers)
        out["sets"][name] = st
        log(f"{name}: " + json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in st.items()}))
    out["all_identical"] = all(s["fragment_arrays_equal"] == s["candidates"] and s["top25_equal_reference"] == s["queries"]
                               and s["ranks_equal_committed_LIN"] == s["queries"] and s["ranks_equal_committed_R0"] == s["queries"]
                               and s["b0_equals_merge"] == s["queries"] and round(s["mrr_deploy"], 4) == s["mrr_exp16b"]
                               for s in out["sets"].values())
    out["runtime_seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(HERE, "equivalence.json"), "w"), indent=2)
    log(f"all identical: {out['all_identical']}")


if __name__ == "__main__":
    main()
