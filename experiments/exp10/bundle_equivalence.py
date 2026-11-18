"""Check that the sub003 asset (submission_bundle_v3/pubchem.parquet, NP >= tau only) reproduces exp10's selected rankings.

For each exp10 query set: rank with (a) exp10's path (window-union PubChem table at NP >= -0.5, filtered by tau in merge) and
(b) the deployment path (load_external on the bundle file). Top-25 lists must be identical, molecule by molecule.
Also checks bundle fingerprints against exp10's for every shared fast key in the query windows.
Run from the project root:  python experiments/exp10/bundle_equivalence.py   -> experiments/exp10/bundle_equivalence.json
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
CACHE = "data/processed/exp10"
BUNDLE = "data/processed/submission_bundle_v3"
SETS = ["e180_class1", "np_class1", "rare_np_class2", "np_class2", "pc_gap"]


def main() -> None:
    from casmi.evaluation import peak_memory_mb
    from casmi.pipeline2 import load_external, merge, score_external

    t0 = time.time()
    st = json.load(open(os.path.join(BUNDLE, "sub003_settings.json")))
    lam, tau, mu = st["lambda"], st["pubchem_tau"], st["pubchem_mu"]

    cand = pq.read_table(os.path.join(CACHE, "pubchem_candidates.parquet"))
    z = np.load(os.path.join(CACHE, "pubchem_fp.npz"))
    sub = cand.take(z["idx"])
    del cand
    ref_args = dict(ext_mass=sub["mass"].to_numpy(), ext_fast=sub["fast_ik14"].to_pylist(), ext_smiles=sub["smiles"].to_pylist(),
                    ext_fp=z["fp"], ext_np=sub["np_score"].to_numpy())
    t1 = time.time()
    ext = load_external(os.path.join(BUNDLE, "pubchem.parquet"))
    load_s = time.time() - t1

    # fingerprints: bundle vs exp10 for shared keys (exp10 rows with NP >= tau)
    keep = ref_args["ext_np"] >= tau
    ref_fp = dict(zip([f for f, k in zip(ref_args["ext_fast"], keep) if k], ref_args["ext_fp"][keep]))
    pos = {}
    lo = np.searchsorted(ext["ext_mass"], ref_args["ext_mass"][keep].min() * (1 - 1e-6))
    hi = np.searchsorted(ext["ext_mass"], ref_args["ext_mass"][keep].max() * (1 + 1e-6), side="right")
    for j, f in enumerate(ext["ext_fast"][lo:hi].to_pylist()):
        if f in ref_fp:
            pos[f] = lo + j
    fp_mismatch = sum(not np.array_equal(ref_fp[f], ext["ext_fp"][j]) for f, j in pos.items())
    out = {"settings": st, "bundle_rows": int(len(ext["ext_mass"])), "load_seconds": round(load_s, 1),
           "fingerprints_compared": len(pos), "fingerprints_expected": len(ref_fp), "fingerprint_mismatches": fp_mismatch,
           "sets": {}}
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    extra = json.load(open(os.path.join(CACHE, "official_keys.json")))
    res = json.load(open(os.path.join(HERE, "results.json")))
    sel = res["selected"]

    def rank_of(mid, lst):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, extra.get(smi))) == mid:
                return i
        return None

    mrr = {}
    for n in SETS:
        scored = pickle.load(open(os.path.join(CACHE, f"scored_{n}.pkl"), "rb"))
        ref_ext = score_external(scored, **ref_args)
        t1 = time.time()
        dep_ext = score_external(scored, **ext)
        dep_s = time.time() - t1
        # candidate level: exp10 PubChem candidates with NP >= tau vs deployment candidates (identity, order, s2, ppm, np)
        ref_f = {k: [c for c in v if c[4] >= tau] for k, v in ref_ext.items()}
        cand_ident = sum([c[:2] for c in ref_f[k]] == [c[:2] for c in dep_ext[k]] for k in ref_f)
        max_ds2 = max((abs(x[2] - y[2]) for k in ref_f for x, y in zip(ref_f[k], dep_ext[k])), default=0.0)
        exact = sum(ref_f[k] == dep_ext[k] for k in ref_f)
        a = merge(scored, lam, external=ref_ext, ext_mu=mu, ext_tau=tau)
        b = merge(scored, lam, external=dep_ext, ext_mu=mu, ext_tau=tau)
        off = merge(scored, lam)
        ra = {k: rank_of(k, a[k]) for k in a}
        rb = {k: rank_of(k, b[k]) for k in b}
        rr = lambda r: sum(1 / v for v in r.values() if v) / len(r)
        mrr[n] = rr(rb)
        out["sets"][n] = {
            "n": len(a), "molecules_in_deploy_output": len(b), "missing": sorted(set(a) - set(b)),
            "candidate_lists_same_identity_and_order": cand_ident, "candidate_tuples_exactly_equal": exact,
            "max_abs_s2_difference": max_ds2, "pubchem_candidates_ref": sum(map(len, ref_f.values())),
            "pubchem_candidates_deploy": sum(map(len, dep_ext.values())),
            "identical_top25": sum(a[k] == b[k] for k in a), "identical_ranks": sum(ra[k] == rb[k] for k in a),
            "mrr_deploy": mrr[n], "mrr_exp10_results_json": res["grid"][sel][n]["mrr@25"],
            "mrr_abs_diff": abs(mrr[n] - res["grid"][sel][n]["mrr@25"]),
            "off_mrr": rr({k: rank_of(k, off[k]) for k in off}), "off_mrr_exp10": res["grid"]["off"][n]["mrr@25"],
            "deploy_score_seconds": round(dep_s, 1)}
        print(n, {k: v for k, v in out["sets"][n].items() if k != "missing"}, flush=True)
    obj = 0.2 * mrr["e180_class1"] + 0.8 * (0.5 * mrr["rare_np_class2"] + 0.5 * mrr["pc_gap"])
    out["objective_deploy"] = obj
    out["objective_exp10"] = res["grid"][sel]["objective"]
    out["all_identical"] = (fp_mismatch == 0 and len(pos) == len(ref_fp)
                            and all(v["identical_top25"] == v["n"] == v["candidate_tuples_exactly_equal"]
                                    and not v["missing"] and v["mrr_abs_diff"] == 0 for v in out["sets"].values()))
    out["peak_memory_mb"] = round(peak_memory_mb(), 1)
    out["runtime_seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(HERE, "bundle_equivalence.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "sets"}, indent=2))


if __name__ == "__main__":
    main()
