"""exp15 recovery audit (independent of run.py's own checks; reads artifacts, changes nothing).

Checks: config hash vs pre-registration; proximity_v2 completeness (a random sample of answers recomputed from scratch must list
every structure key with Tanimoto >= 0.45 at the same value); exclusion sets recomputed from proximity_v2 with run.py's rule and
compared with each scoring cache's .excl_sha256 sidecar; nearest remaining relative per variant from the complete lists; for each
cache whose sidecar matches: molecules scored, and no excluded key among neighbours or training candidates.
Usage:  python experiments/exp15/recovery_audit.py [--sample 25]   -> experiments/exp15/recovery_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
CACHE = os.path.join(ROOT, "data/processed/exp15")
VARIANTS = {"P100": None, "P070": 0.7, "P050": 0.5}
PREREG = "503572bfaee96ae0a04209d7e4801a3220e7f42357bb6334e3cc57614320416d"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=25)
    args = ap.parse_args()
    from casmi.pipeline2 import _POP, _fp_matrix

    out = {}
    cfg_sha = hashlib.sha256(open(os.path.join(HERE, "config.json"), "rb").read()).hexdigest()
    out["config_sha256"] = cfg_sha
    out["config_matches_preregistration"] = cfg_sha == PREREG
    pops = json.load(open(os.path.join(HERE, "populations.json")))
    prox = pickle.load(open(os.path.join(CACHE, "proximity_v2.pkl"), "rb"))
    answers = {p: v["answers"] for p, v in pops.items()}
    out["proximity_v2_covers_all_answers"] = all(k in prox for a in answers.values() for k in a)

    # completeness: recompute a random sample from scratch
    smap = pq.read_table(os.path.join(ROOT, "data/processed/submission_bundle_v2/structure_map.parquet"), columns=["scoring_ik14", "fp"])
    s_key = smap["scoring_ik14"].to_pylist()
    fp = _fp_matrix(smap["fp"])
    nbits = _POP[fp].sum(axis=1).astype(np.float64)
    keys_u, code = np.unique(np.array(s_key, dtype=object), return_inverse=True)
    rows_of = {}
    for i, k in enumerate(s_key):
        rows_of.setdefault(k, []).append(i)
    rng = np.random.default_rng(20261116)
    sample = [k for p in answers for k in rng.choice(sorted(answers[p]), min(args.sample, len(answers[p])), replace=False)]
    bad = []
    for k in sample:
        best = np.zeros(len(s_key))
        for i in rows_of.get(k, []):
            a = fp[i]
            inter = _POP[np.bitwise_and(fp, a)].sum(axis=1).astype(np.float64)
            best = np.maximum(best, inter / np.maximum(nbits + float(_POP[a].sum()) - inter, 1))
        per_key = np.zeros(len(keys_u))
        np.maximum.at(per_key, code, best)
        per_key[np.searchsorted(keys_u, k)] = -1.0
        truth = {keys_u[j]: float(per_key[j]) for j in np.flatnonzero(per_key >= 0.45)}
        stored = dict(prox[k])
        if any(kk not in stored or abs(stored[kk] - tv) > 1e-12 for kk, tv in truth.items()):
            bad.append(k)
    out["proximity_completeness_sample"] = {"answers_checked": len(sample), "answers_with_missing_or_different_relatives": len(bad),
                                            "examples": bad[:5]}
    del fp

    # exclusion sets, sidecars, nearest relatives, leakage in valid caches
    caches = {}
    for p, A in answers.items():
        for v, t in VARIANTS.items():
            ex = set(A)
            if t is not None:
                for k in A:
                    ex |= {kk for kk, tv in prox[k] if tv >= t}
            sha = hashlib.sha256("\n".join(sorted(ex)).encode()).hexdigest()
            cpath = os.path.join(CACHE, f"scored_{p}_{v}.pkl")
            side = cpath + ".excl_sha256"
            entry = {"excluded_keys": len(ex), "exclusion_sha256": sha, "cache_exists": os.path.exists(cpath),
                     "sidecar_exists": os.path.exists(side),
                     "sidecar_matches": os.path.exists(side) and open(side).read().strip() == sha,
                     "superseded_copy_present": os.path.exists(cpath + ".superseded")}
            near = []
            for k in A:
                nxt = next(((kk, tv) for kk, tv in prox[k] if kk not in ex), None)
                near.append(nxt[1] if nxt else None)
            entry["answers_without_remaining_relative_in_list"] = sum(x is None for x in near)
            vals = [x for x in near if x is not None]
            entry["nearest_relative_max"] = max(vals) if vals else None
            entry["nearest_below_threshold"] = (t is None) or all(x < t for x in vals)
            if entry["cache_exists"] and entry["sidecar_matches"]:
                sc = pickle.load(open(cpath, "rb"))
                entry["molecules_scored"] = len(sc)
                entry["molecules_expected"] = len(A)
                entry["excluded_in_neighbours"] = sum(1 for d in sc.values() for kk, _ in d["nb_struct"] if kk in ex)
                entry["excluded_in_training_candidates"] = sum(1 for d in sc.values() for c in d["train"] if c[0] in ex)
                entry["usable"] = (entry["molecules_scored"] == len(A) and entry["excluded_in_neighbours"] == 0
                                   and entry["excluded_in_training_candidates"] == 0 and entry["nearest_below_threshold"])
            else:
                entry["usable"] = False
            caches[f"{p}/{v}"] = entry
    out["caches"] = caches
    json.dump(out, open(os.path.join(HERE, "recovery_audit.json"), "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
