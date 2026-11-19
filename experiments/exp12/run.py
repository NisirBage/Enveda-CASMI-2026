"""exp12: single-edit candidate generation from spectral neighbours on top of sub002. See config.json (pre-registered).

Run from the project root:  python experiments/exp12/run.py [--workers 6]
Caches (git-ignored) in data/processed/exp12/. Writes experiments/exp12/{results.json, per_molecule.csv}.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import pickle
import platform
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "exp05"))
CFG = json.load(open(os.path.join(HERE, "config.json")))
TRAIN = "data/raw/train.parquet"
ASSETS = "data/processed/submission_bundle_v2"
CACHE = "data/processed/exp12"
LAM = 1.5
OBJ = {"np_class1": 0.2, "np_class2": 0.3, "np_class3": 0.5}


def _gen(smi):
    from casmi.generate import edit_products
    return smi, edit_products(smi)


def _fp(smi):
    from casmi.fingerprints import morgan_fp_bytes
    return morgan_fp_bytes(smi)


def _comp(smi):
    from casmi.identity import heavy_atom_composition
    try:
        return heavy_atom_composition(smi)
    except Exception:
        return None


def _official(smi):
    from casmi.identity import canonicalize_smiles_to_ik14
    try:
        return canonicalize_smiles_to_ik14(smi)
    except Exception:
        return None


def rr(r):
    return 1.0 / r if r and r <= 25 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--official", action="store_true", help="also score selected and baseline with the official scorer")
    args = ap.parse_args()
    import rdkit

    from casmi.evaluation import peak_memory_mb
    from casmi.pipeline2 import _POP, Config, merge, score_candidates
    from casmi.splits import load_query_set
    from run import query_table

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    res = {"config": CFG, "regression_vs_exp10": {}}

    # ---- 1. scored sets with neighbour structures (exp11 caches where available) -------------------------
    src = {"np_class1": None, "e180_class1": None, "np_class2": "data/processed/exp11/scored_np_class2.pkl",
           "rare_np_class2": "data/processed/exp11/scored_rare_np_class2.pkl", "pc_gap": "data/processed/exp11/scored_pc_gap.pkl"}
    scored, answers = {}, {}
    for name, p in src.items():
        qs = load_query_set(name, "v5")
        answers[name] = qs.answers
        p = p or os.path.join(CACHE, f"scored_{name}.pkl")
        if not os.path.exists(p):
            q = qs.queries
            rid = np.array(sorted(q["row_id"].to_pylist()), dtype=np.int64)
            test = query_table(rid, dict(zip(q["row_id"].to_pylist(), q["scoring_ik14"].to_pylist())))
            sc = score_candidates(test, TRAIN, ASSETS, Config(), reference_row_mask=qs.reference_mask,
                                  log=lambda s, n=name: print(f"    {n} {s}", flush=True))
            pickle.dump(sc, open(p, "wb"))
        scored[name] = pickle.load(open(p, "rb"))
        old = pickle.load(open(f"data/processed/exp10/scored_{name}.pkl", "rb"))
        res["regression_vs_exp10"][name] = merge(old, LAM) == merge(scored[name], LAM)
        log(f"{name}: {len(scored[name])} molecules; sub002 ranking identical to exp10: {res['regression_vs_exp10'][name]}")
    c3 = {r["scoring_ik14"] for r in csv.DictReader(open("experiments/exp11/per_molecule.csv", encoding="utf-8"))
          if r["population"] == "C3"}
    scored["C3"] = {k: v for k, v in scored["pc_gap"].items() if k in c3}
    answers["C3"] = {k: v for k, v in answers["pc_gap"].items() if k in c3}
    del scored["pc_gap"], answers["pc_gap"]

    # ---- 2. np_class3: np_class2 with the answer removed from COCONUT ---------------------------------------
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    kpath = os.path.join(CACHE, "official_keys.json")
    okeys = json.load(open(kpath)) if os.path.exists(kpath) else {}
    okeys.update({k: v for k, v in json.load(open("data/processed/exp10/official_keys.json")).items() if k not in okeys})
    ans_all = {k: v for n in answers for k, v in answers[n].items()}
    with Pool(args.workers) as pool:
        acomp = dict(zip(ans_all, pool.map(_comp, list(ans_all.values()))))
        cc = sorted({s for d in scored["np_class2"].values() for _, s, *_ in d["coconut"] if s not in key_cache and s not in okeys})
        ccomp = dict(zip(cc, pool.map(_comp, cc, chunksize=64)))
        same = sorted({s for m, d in scored["np_class2"].items() for _, s, *_ in d["coconut"]
                       if s in ccomp and ccomp[s] is not None and ccomp[s] == acomp[m]})
        okeys.update(zip(same, pool.map(_official, same, chunksize=8)))
    sc3, removed = {}, 0
    for mid, d in scored["np_class2"].items():
        d3 = copy.copy(d)
        bad = {f for f, s, *_ in d["coconut"] if f in iks.get(mid, ()) or key_cache.get(s, okeys.get(s)) == mid}
        d3["coconut"] = [c for c in d["coconut"] if c[0] not in bad]
        d3["exclude_fast"] = d["exclude_fast"] - bad
        removed += len(d["coconut"]) - len(d3["coconut"])
        sc3[mid] = d3
    scored["np_class3"], answers["np_class3"] = sc3, dict(answers["np_class2"])
    res["np_class3"] = {"n": len(sc3), "coconut_candidates_removed": removed,
                        "molecules_with_answer_removed": sum(len(scored["np_class2"][m]["coconut"]) != len(sc3[m]["coconut"]) for m in sc3)}
    log(f"np_class3: {res['np_class3']}")

    # ---- 3. generate single-edit products of all neighbours --------------------------------------------------
    nbs = sorted({s for n in scored for d in scored[n].values() for _, s in d["nb_struct"]})
    ppath = os.path.join(CACHE, "products.pkl")
    prods = pickle.load(open(ppath, "rb")) if os.path.exists(ppath) else {}
    todo = [s for s in nbs if s not in prods]
    log(f"neighbour structures: {len(nbs):,} ({len(todo):,} to generate)")
    if todo:
        with Pool(args.workers) as pool:
            for i, (s, p) in enumerate(pool.imap_unordered(_gen, todo, chunksize=8), 1):
                prods[s] = p
                if i % 2000 == 0:
                    log(f"  generated {i:,}/{len(todo):,}")
        pickle.dump(prods, open(ppath, "wb"))
    res["generation"] = {"neighbour_structures": len(nbs), "products_total": sum(map(len, prods.values())),
                         "products_per_neighbour_median": float(np.median([len(prods[s]) for s in nbs]))}
    log(f"generation: {res['generation']}")

    # per molecule: products within 10 ppm, deduplicated, minus training/COCONUT candidates
    gen_c = {}
    for n in scored:
        gen_c[n] = {}
        for mid, d in scored[n].items():
            m = d["mass"]
            seen, lst = set(), []
            if math.isfinite(m):
                for _, s in d["nb_struct"]:
                    for rule, smi, mass, key in prods.get(s, ()):
                        if abs(mass - m) / m * 1e6 <= 10 and key not in seen and key not in d["exclude_fast"]:
                            seen.add(key)
                            lst.append((key, smi, abs(mass - m) / m * 1e6, rule))
            gen_c[n][mid] = lst
    allp = sorted({c[1] for n in gen_c for v in gen_c[n].values() for c in v})
    log(f"in-window generated candidates: {sum(len(v) for n in gen_c for v in gen_c[n].values()):,} ({len(allp):,} distinct SMILES)")
    with Pool(args.workers) as pool:
        fps = dict(zip(allp, pool.map(_fp, allp, chunksize=256)))
        pcomp = dict(zip(allp, pool.map(_comp, allp, chunksize=256)))
        need = sorted({c[1] for n in gen_c for mid, v in gen_c[n].items() for c in v
                       if pcomp[c[1]] is not None and pcomp[c[1]] == acomp[mid] and c[1] not in okeys})
        log(f"official keys for {len(need):,} same-composition generated candidates")
        okeys.update(zip(need, pool.map(_official, need, chunksize=8)))
    json.dump(okeys, open(kpath, "w"))

    external, reach = {}, {}
    for n in scored:
        external[n], reach[n] = {}, {}
        for mid, d in scored[n].items():
            top_fp, w = d["nb"]
            lst = []
            for key, smi, ppm, rule in gen_c[n][mid]:
                f = np.frombuffer(fps[smi], np.uint8)
                if len(w) and w.sum() > 0:
                    inter = _POP[np.bitwise_and(f[None, :], top_fp)].sum(axis=1).astype(np.float64)
                    den = float(_POP[f].sum()) + _POP[top_fp].sum(axis=1) - inter
                    s2 = float(np.dot(w, np.where(den > 0, inter / np.maximum(den, 1), 0.0)) / w.sum())
                else:
                    s2 = 0.0
                lst.append((key, smi, s2, ppm, 0.0))
            external[n][mid] = lst
            reach[n][mid] = next((rule for key, smi, ppm, rule in gen_c[n][mid] if okeys.get(smi) == mid), None)
    res["reachability"] = {n: {"answer_generated": sum(v is not None for v in reach[n].values()), "n": len(reach[n]),
                               "share": round(sum(v is not None for v in reach[n].values()) / len(reach[n]), 4),
                               "candidates_median": float(np.median([len(v) for v in external[n].values()])),
                               "candidates_p90": float(np.percentile([len(v) for v in external[n].values()], 90)),
                               "by_rule": {r: sum(1 for v in reach[n].values() if v == r) for r in sorted({v for v in reach[n].values() if v})}}
                         for n in scored}
    log("reachability " + json.dumps({n: (v["answer_generated"], v["n"]) for n, v in res["reachability"].items()}))

    # ---- 4. grid -----------------------------------------------------------------------------------------
    def ranks(n, mu):
        r = {}
        ext = external[n] if mu > 0 else None  # mu_g = 0 is exactly sub002 (no generated candidates at all)
        for mid, lst in merge(scored[n], LAM, external=ext, ext_mu=mu, ext_tau=-math.inf).items():
            pos = None
            for i, (kind, ident, smi) in enumerate(lst, 1):
                key = ident if kind == "train" else key_cache.get(smi, okeys.get(smi))
                if key == mid:
                    pos = i
                    break
            r[mid] = pos
        return r

    # official keys for top-25 COCONUT entries not in the cache (same composition), as in exp05/exp10
    with Pool(args.workers) as pool:
        miss = sorted({smi for n in scored for mu in CFG["grid"]["mu_g"]
                       for mid, lst in merge(scored[n], LAM, external=external[n] if mu > 0 else None, ext_mu=mu,
                                             ext_tau=-math.inf).items()
                       for kind, _, smi in lst if kind == "coconut" and smi not in key_cache and smi not in okeys})
        mc = dict(zip(miss, pool.map(_comp, miss, chunksize=64)))
        need = [s for s in miss if mc[s] is not None and any(mc[s] == acomp[m] for n in scored for m in scored[n])]
        okeys.update(zip(need, pool.map(_official, need, chunksize=8)))
    json.dump(okeys, open(kpath, "w"))

    R = {(n, mu): ranks(n, mu) for n in scored for mu in CFG["grid"]["mu_g"]}
    res["mu0_equals_sub002_merge"] = {n: all(merge({k: scored[n][k]}, LAM) == merge({k: scored[n][k]}, LAM, external=None)
                                             for k in list(scored[n])[:5]) for n in scored}
    grid = {}
    for mu in CFG["grid"]["mu_g"]:
        g = {}
        for n in scored:
            mids = sorted(scored[n])
            x = np.array([rr(R[(n, mu)][k]) for k in mids])
            b = np.array([rr(R[(n, 0.0)][k]) for k in mids])
            d = x - b
            se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")
            g[n] = {"n": len(d), "mrr@25": float(x.mean()), "recall@25": float(np.mean([bool(R[(n, mu)][k]) for k in mids])),
                    "diff_vs_sub002": float(d.mean()), "se": se, "n_better": int((d > 0).sum()), "n_worse": int((d < 0).sum())}
        g["objective"] = sum(w * g[n]["mrr@25"] for n, w in OBJ.items())
        g["objective_diff"] = sum(w * g[n]["diff_vs_sub002"] for n, w in OBJ.items())
        # np_class2 and np_class3 share molecules: combine as one paired per-molecule difference, not as independent SEs
        mids = sorted(scored["np_class2"])
        dm = np.array([0.3 * (rr(R[("np_class2", mu)][k]) - rr(R[("np_class2", 0.0)][k]))
                       + 0.5 * (rr(R[("np_class3", mu)][k]) - rr(R[("np_class3", 0.0)][k]))
                       + 0.2 * (rr(R[("np_class1", mu)][k]) - rr(R[("np_class1", 0.0)][k])) for k in mids])
        g["objective_se_paired"] = float(dm.std(ddof=1) / math.sqrt(len(dm)))
        grid[str(mu)] = g
        log(f"mu_g={mu}: obj={g['objective']:.4f} (diff {g['objective_diff']:+.4f} ± {g['objective_se_paired']:.4f}) "
            + json.dumps({n: round(g[n]["mrr@25"], 4) for n in scored}))
    res["grid"] = grid
    best = max(CFG["grid"]["mu_g"], key=lambda mu: grid[str(mu)]["objective"])
    gb = grid[str(best)]
    res["selected_mu_g"] = best
    res["decision"] = {
        "objective_gain": gb["objective_diff"], "objective_se": gb["objective_se_paired"],
        "c1_gain_gt_2se": gb["objective_diff"] > 2 * gb["objective_se_paired"],
        "np_class1_cost": -gb["np_class1"]["diff_vs_sub002"], "np_class2_cost": -gb["np_class2"]["diff_vs_sub002"],
        "c2_costs_le_0.03": -gb["np_class1"]["diff_vs_sub002"] <= 0.03 and -gb["np_class2"]["diff_vs_sub002"] <= 0.03,
        "np_class3_gain": gb["np_class3"]["diff_vs_sub002"], "np_class3_se": gb["np_class3"]["se"],
        "c3_np_class3_gain_gt_2se": gb["np_class3"]["diff_vs_sub002"] > 2 * gb["np_class3"]["se"]}
    res["decision"]["rule_met"] = bool(best != 0.0 and res["decision"]["c1_gain_gt_2se"] and res["decision"]["c2_costs_le_0.03"]
                                       and res["decision"]["c3_np_class3_gain_gt_2se"])
    log(f"selected mu_g={best}; decision {json.dumps(res['decision'])}")

    if args.official:  # added after the first results (evaluation only): confirm key-based MRR with the ported official scorer
        from casmi.evaluation import official_mrr
        offi = {}
        for mu in (0.0, best):
            for n in scored:
                ranked = merge(scored[n], LAM, external=external[n] if mu > 0 else None, ext_mu=mu, ext_tau=-math.inf)
                mrr, _ = official_mrr({m: [x[2] for x in v] for m, v in ranked.items()}, answers[n])
                offi[f"mu_g={mu} {n}"] = {"official": mrr, "key_based": grid[str(mu)][n]["mrr@25"]}
                log(f"official mu_g={mu} {n}: {mrr:.4f} (key-based {grid[str(mu)][n]['mrr@25']:.4f})")
        json.dump(offi, open(os.path.join(HERE, "official.json"), "w"), indent=2)

    rows = []
    for n in scored:
        for mid in sorted(scored[n]):
            rows.append({"set": n, "scoring_ik14": mid, "rank_sub002": R[(n, 0.0)][mid] or "", "rank_selected": R[(n, best)][mid] or "",
                         "n_generated": len(external[n][mid]), "answer_generated_by": reach[n][mid] or ""})
    with open(os.path.join(HERE, "per_molecule.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    res["peak_memory_mb"] = round(peak_memory_mb(), 1)
    res["versions"] = {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__}
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
    log("done")


if __name__ == "__main__":
    main()
