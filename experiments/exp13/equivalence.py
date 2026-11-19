"""exp13 (deployment, not science): stage-by-stage equivalence of sub004's precomputed path with exp12 (commit 4a00af4).

Reference = exp12's own caches (data/processed/exp12/products.pkl, scored_*.pkl, official_keys.json) and the candidate walk
and scoring copied verbatim from experiments/exp12/run.py. Deployment = casmi.generated on data/processed/generated_v1.
Both sides use the same scored caches (identical neighbours by construction; their hashes are recorded).
For every query of the six exp12 sets, compares: neighbour list, parents present in the asset, products per parent
(rule, SMILES, mass, key, order), mass-filter decisions, deduplicated candidate lists, scores, top-25 at mu_g = 1.0 and 0,
reciprocal ranks; then ties the reference back to exp12's committed per_molecule.csv / results.json / official.json, and
runs the official scorer on the deployment rankings.
Usage:  python experiments/exp13/equivalence.py [--official]   -> experiments/exp13/equivalence.json
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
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
EXP12 = os.path.join(ROOT, "experiments", "exp12")
LAM, MU = 1.5, 1.0
SRC = {"np_class1": "data/processed/exp12/scored_np_class1.pkl", "e180_class1": "data/processed/exp12/scored_e180_class1.pkl",
       "np_class2": "data/processed/exp11/scored_np_class2.pkl", "rare_np_class2": "data/processed/exp11/scored_rare_np_class2.pkl",
       "pc_gap": "data/processed/exp11/scored_pc_gap.pkl"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def rr(r):
    return 1.0 / r if r and r <= 25 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true")
    args = ap.parse_args()
    from casmi.generated import GeneratedAsset, generated_candidates, score_generated
    from casmi.pipeline2 import _POP, merge
    from casmi.splits import load_query_set

    t0 = time.time()
    out = {"reference_commit": "4a00af4", "inputs": {}, "sets": {}}
    for p in list(SRC.values()) + ["data/processed/exp12/products.pkl", "data/processed/exp12/official_keys.json"]:
        out["inputs"][p] = sha(os.path.join(ROOT, p))
    out["inputs"]["generated_v1_manifest"] = json.load(open(os.path.join(ROOT, "data/processed/generated_v1/gen_manifest.json")))["outputs"]

    # ---- scored sets, C3 and np_class3 exactly as exp12/run.py builds them -------------------------------
    scored, answers = {}, {}
    for n, p in SRC.items():
        scored[n] = pickle.load(open(os.path.join(ROOT, p), "rb"))
        answers[n] = load_query_set(n, "v5").answers
    c3 = {r["scoring_ik14"] for r in csv.DictReader(open(os.path.join(ROOT, "experiments/exp11/per_molecule.csv"), encoding="utf-8"))
          if r["population"] == "C3"}
    scored["C3"] = {k: v for k, v in scored["pc_gap"].items() if k in c3}
    answers["C3"] = {k: v for k, v in answers["pc_gap"].items() if k in c3}
    del scored["pc_gap"], answers["pc_gap"]
    st = pq.read_table(os.path.join(ROOT, "data/interim/structures.parquet"), columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    kc = pq.read_table(os.path.join(ROOT, "data/interim/coconut_scoring_keys.parquet"))
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    okeys = json.load(open(os.path.join(ROOT, "data/processed/exp12/official_keys.json")))
    sc3 = {}
    for mid, d in scored["np_class2"].items():
        d3 = copy.copy(d)
        bad = {f for f, s, *_ in d["coconut"] if f in iks.get(mid, ()) or key_cache.get(s, okeys.get(s)) == mid}
        d3["coconut"] = [c for c in d["coconut"] if c[0] not in bad]
        d3["exclude_fast"] = d["exclude_fast"] - bad
        sc3[mid] = d3
    scored["np_class3"], answers["np_class3"] = sc3, dict(answers["np_class2"])

    # ---- reference (exp12 code, verbatim) ------------------------------------------------------------------
    prods = pickle.load(open(os.path.join(ROOT, "data/processed/exp12/products.pkl"), "rb"))
    from casmi.fingerprints import morgan_fp_bytes  # reference fingerprints computed as exp12 did (RDKit, reference side only)
    A = GeneratedAsset(os.path.join(ROOT, "data/processed/generated_v1"))
    log = lambda s: print(f"[{time.time()-t0:6.1f}s] {s}", flush=True)
    log("loaded")
    exp12_rows = list(csv.DictReader(open(os.path.join(EXP12, "per_molecule.csv"), encoding="utf-8")))
    exp12_rank = {(r["set"], r["scoring_ik14"]): (int(r["rank_selected"]) if r["rank_selected"] else None) for r in exp12_rows}
    exp12_res = json.load(open(os.path.join(EXP12, "results.json")))

    fp_cache = {}
    ranked_dep = {}
    for n in scored:
        S = {k: 0 for k in ("queries", "parents_checked", "parents_missing_in_asset", "products_identical_parents",
                            "products_compared", "mass_filter_decisions", "mass_filter_mismatches", "candidate_lists_identical",
                            "scores_identical", "top25_identical_mu1", "top25_identical_mu0", "rank_identical",
                            "rank_equals_exp12_committed")}
        ref_ext, gen = {}, {}
        for mid, d in scored[n].items():
            S["queries"] += 1
            m = d["mass"]
            # stages 2-5: parents and products, mass decisions
            for _, s in d["nb_struct"]:
                S["parents_checked"] += 1
                if s not in A.parent_id:
                    S["parents_missing_in_asset"] += 1
                    continue
                dep = [(r, smi, mass, k) for r, smi, mass, k, _ in A.products_of(s)]
                ref = list(prods.get(s, ()))
                S["products_identical_parents"] += dep == ref
                S["products_compared"] += len(ref)
                if math.isfinite(m):
                    for x, y in zip(ref, dep):
                        S["mass_filter_decisions"] += 1
                        S["mass_filter_mismatches"] += (abs(x[2] - m) / m * 1e6 <= 10) != (abs(y[2] - m) / m * 1e6 <= 10)
            # stage 6: reference candidate walk (exp12 verbatim)
            seen, lst = set(), []
            if math.isfinite(m):
                for _, s in d["nb_struct"]:
                    for rule, smi, mass, key in prods.get(s, ()):
                        if abs(mass - m) / m * 1e6 <= 10 and key not in seen and key not in d["exclude_fast"]:
                            seen.add(key)
                            lst.append((key, smi, abs(mass - m) / m * 1e6, rule))
            # stage 7: reference scores (exp12 verbatim)
            top_fp, w = d["nb"]
            rl = []
            for key, smi, ppm, rule in lst:
                if smi not in fp_cache:
                    fp_cache[smi] = morgan_fp_bytes(smi)
                f = np.frombuffer(fp_cache[smi], np.uint8)
                if len(w) and w.sum() > 0:
                    inter = _POP[np.bitwise_and(f[None, :], top_fp)].sum(axis=1).astype(np.float64)
                    den = float(_POP[f].sum()) + _POP[top_fp].sum(axis=1) - inter
                    s2 = float(np.dot(w, np.where(den > 0, inter / np.maximum(den, 1), 0.0)) / w.sum())
                else:
                    s2 = 0.0
                rl.append((key, smi, s2, ppm, 0.0))
            ref_ext[mid] = rl
            gen[mid] = lst
        dc = generated_candidates(scored[n], A)
        de = score_generated(scored[n], dc, A)
        for mid in scored[n]:
            S["candidate_lists_identical"] += [x[:4] for x in dc[mid]] == gen[mid]
            S["scores_identical"] += de[mid] == ref_ext[mid]
        a1 = merge(scored[n], LAM, external=ref_ext, ext_mu=MU, ext_tau=-math.inf)
        b1 = merge(scored[n], LAM, external=de, ext_mu=MU, ext_tau=-math.inf)
        b0 = merge(scored[n], LAM)  # mu_g = 0: no generated candidates (sub002)
        ranked_dep[n] = b1
        for mid in scored[n]:
            S["top25_identical_mu1"] += a1[mid] == b1[mid]
            S["top25_identical_mu0"] += b0[mid] == merge({mid: scored[n][mid]}, LAM)[mid]

        def rank(lst, mid):
            for i, (kind, ident, smi) in enumerate(lst, 1):
                if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                    return i
            return None
        ra = {mid: rank(a1[mid], mid) for mid in scored[n]}
        rb = {mid: rank(b1[mid], mid) for mid in scored[n]}
        r0 = {mid: rank(b0[mid], mid) for mid in scored[n]}
        S["rank_identical"] = sum(ra[k] == rb[k] for k in ra)
        S["rank_equals_exp12_committed"] = sum(rb[k] == exp12_rank[(n, k)] for k in rb)
        # aggregate exactly as exp12/run.py does (numpy mean over molecules in sorted order); run 1 used sum()/len and
        # differed from results.json by <= 2.2e-16 on three sets with identical per-query ranks (summation order only)
        mids_sorted = sorted(scored[n])
        S["mrr_deploy_mu1"] = float(np.array([rr(rb[k]) for k in mids_sorted]).mean())
        S["mrr_exp12_results_mu1"] = exp12_res["grid"]["1.0"][n]["mrr@25"]
        S["mrr_deploy_mu0"] = float(np.array([rr(r0[k]) for k in mids_sorted]).mean())
        S["mrr_exp12_results_mu0"] = exp12_res["grid"]["0.0"][n]["mrr@25"]
        S["answer_generated"] = sum(1 for mid in scored[n] if any(okeys.get(x[1]) == mid for x in dc[mid]))
        S["answer_generated_exp12"] = exp12_res["reachability"][n]["answer_generated"]
        out["sets"][n] = S
        log(f"{n}: " + json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in S.items()}))
    obj = sum(w * out["sets"][n]["mrr_deploy_mu1"] for n, w in {"np_class1": 0.2, "np_class2": 0.3, "np_class3": 0.5}.items())
    out["objective_deploy_mu1"] = obj
    out["objective_exp12"] = exp12_res["grid"]["1.0"]["objective"]

    if args.official:
        from casmi.evaluation import official_mrr
        ref_off = json.load(open(os.path.join(EXP12, "official.json")))
        out["official"] = {}
        for n in scored:
            mrr, _ = official_mrr({m: [x[2] for x in v] for m, v in ranked_dep[n].items()}, answers[n])
            out["official"][n] = {"deploy": mrr, "exp12_official": ref_off[f"mu_g=1.0 {n}"]["official"]}
            log(f"official {n}: deploy {mrr:.6f} vs exp12 {ref_off[f'mu_g=1.0 {n}']['official']:.6f}")
    out["all_stages_identical"] = all(
        S["parents_missing_in_asset"] == 0 and S["products_identical_parents"] == S["parents_checked"]
        and S["mass_filter_mismatches"] == 0 and S["candidate_lists_identical"] == S["queries"]
        and S["scores_identical"] == S["queries"] and S["top25_identical_mu1"] == S["queries"]
        and S["top25_identical_mu0"] == S["queries"] and S["rank_identical"] == S["queries"]
        and S["rank_equals_exp12_committed"] == S["queries"] and S["mrr_deploy_mu1"] == S["mrr_exp12_results_mu1"]
        and S["mrr_deploy_mu0"] == S["mrr_exp12_results_mu0"] for S in out["sets"].values())
    out["runtime_seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(HERE, "equivalence.json"), "w"), indent=2)
    log(f"all stages identical: {out['all_stages_identical']}")


if __name__ == "__main__":
    main()
