"""exp11: class-3 diagnostic. See config.json (pre-registered).

Run from the project root:  python experiments/exp11/run.py [--workers 6]
Caches (git-ignored): data/processed/exp11/scored_<set>.pkl, official_keys.json.
Writes experiments/exp11/{results.json, per_molecule.csv}.
"""

from __future__ import annotations

import argparse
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
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "exp05"))
CFG = json.load(open(os.path.join(HERE, "config.json")))
TRAIN = "data/raw/train.parquet"
ASSETS = "data/processed/submission_bundle_v2"
CACHE = "data/processed/exp11"
SETS = ["pc_gap", "rare_np_class2"]

# 24 common natural-product modifications (monoisotopic mass differences, Da)
TRANSFORMS = {
    "CH2 (methyl)": 14.01565, "O (hydroxyl)": 15.99491, "H2 (reduction)": 2.01565, "H2O": 18.01056, "CO": 27.99491,
    "CO2": 43.98983, "C2H2O (acetyl)": 42.01056, "CH2O": 30.01056, "C2H4": 28.03130, "NH": 15.01090, "NH3": 17.02655,
    "C6H10O5 (hexose)": 162.05282, "C5H8O4 (pentose)": 132.04226, "C6H10O4 (deoxyhexose)": 146.05791,
    "C6H8O6 (glucuronide)": 176.03209, "SO3 (sulfate)": 79.95682, "HPO3 (phosphate)": 79.96633,
    "C2H3NO (glycine)": 57.02146, "C2H5NO2S (taurine)": 107.00410, "C3H2O3 (malonyl)": 86.00039,
    "C5H8 (prenyl)": 68.06260, "C7H4O4 (galloyl)": 152.01096, "C9H6O2 (coumaroyl)": 146.03678,
    "C10H8O3 (feruloyl)": 176.04734,
}
TOL = 0.003


def _measure(args):
    """Structural relation between an answer and its neighbours (RDKit; runs in a worker)."""
    ans_smi, nbs = args
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFMCS, rdFingerprintGenerator
    from rdkit.Chem.Descriptors import ExactMolWt

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    a = Chem.MolFromSmiles(ans_smi)
    if a is None:
        return None
    fa, ma, na = gen.GetFingerprint(a), ExactMolWt(a), a.GetNumHeavyAtoms()
    out = {"tanimoto_max": 0.0, "edit_min": None, "edit_timeouts": 0, "substructure": False, "transforms": [],
           "edit_min_neighbour_rank": None}
    for rank, smi in enumerate(nbs, 1):
        n = Chem.MolFromSmiles(smi)
        if n is None:
            continue
        out["tanimoto_max"] = max(out["tanimoto_max"], DataStructs.TanimotoSimilarity(fa, gen.GetFingerprint(n)))
        if a.HasSubstructMatch(n) or n.HasSubstructMatch(a):
            out["substructure"] = True
        d = abs(ma - ExactMolWt(n))
        out["transforms"] += [t for t, v in TRANSFORMS.items() if abs(d - v) <= TOL]
        r = rdFMCS.FindMCS([a, n], timeout=2, ringMatchesRingOnly=True, completeRingsOnly=True)
        if r.canceled:
            out["edit_timeouts"] += 1
        e = (na - r.numAtoms) + (n.GetNumHeavyAtoms() - r.numAtoms)
        if out["edit_min"] is None or e < out["edit_min"]:
            out["edit_min"], out["edit_min_neighbour_rank"] = e, rank
    out["transforms"] = sorted(set(out["transforms"]))
    return out


def _official(smi):
    from casmi.identity import canonicalize_smiles_to_ik14
    try:
        return canonicalize_smiles_to_ik14(smi)
    except Exception:
        return None


def _comp(smi):
    from casmi.identity import heavy_atom_composition
    try:
        return heavy_atom_composition(smi)
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    import rdkit

    from casmi.evaluation import peak_memory_mb
    from casmi.pipeline2 import Config, merge, score_candidates
    from casmi.splits import load_query_set
    from run import query_table

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    res = {"config": CFG, "regression_vs_exp10": {}}

    # ---- 1. rescore with neighbour structures; must reproduce exp10's sub002 ranking -------------------
    scored, qsets = {}, {}
    for name in SETS:
        qs = qsets[name] = load_query_set(name, "v5")
        cpath = os.path.join(CACHE, f"scored_{name}.pkl")
        if os.path.exists(cpath):
            scored[name] = pickle.load(open(cpath, "rb"))
        else:
            q = qs.queries
            rid = np.array(sorted(q["row_id"].to_pylist()), dtype=np.int64)
            test = query_table(rid, dict(zip(q["row_id"].to_pylist(), q["scoring_ik14"].to_pylist())))
            scored[name] = score_candidates(test, TRAIN, ASSETS, Config(), reference_row_mask=qs.reference_mask,
                                            log=lambda s, n=name: print(f"    {n} {s}", flush=True))
            pickle.dump(scored[name], open(cpath, "wb"))
        old = pickle.load(open(f"data/processed/exp10/scored_{name}.pkl", "rb"))
        res["regression_vs_exp10"][name] = merge(old, 1.5) == merge(scored[name], 1.5)
        log(f"{name}: {len(scored[name])} molecules; sub002 ranking identical to exp10: {res['regression_vs_exp10'][name]}")

    # ---- 2. populations ------------------------------------------------------------------------------------
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    gap = qsets["pc_gap"].molecules.to_pydict()
    ans_smi = dict(zip(gap["scoring_ik14"], gap["answer_smiles"]))
    ans_np = dict(zip(gap["scoring_ik14"], gap["np_score"]))
    wanted = pa.array(sorted({i for k in gap["scoring_ik14"] for i in iks[k]}))
    keys = pq.read_table("data/processed/exp10/pubchem_candidates.parquet", columns=["fast_ik14"])["fast_ik14"]
    in_pc = set(pc.filter(wanted, pc.is_in(wanted, value_set=keys.combine_chunks())).to_pylist())
    del keys
    # official-key check: any COCONUT candidate, and same-composition PubChem candidates in the window, matching the answer
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    cand = pq.read_table("data/processed/exp10/pubchem_candidates.parquet", columns=["smiles", "mass"])
    cmass = cand["mass"].to_numpy()
    need = {}
    with Pool(args.workers) as pool:
        acomp = dict(zip(gap["scoring_ik14"], pool.map(_comp, gap["answer_smiles"])))
        win = {}
        for mid in gap["scoring_ik14"]:
            m = scored["pc_gap"][mid]["mass"]
            smis = [s for _, s, *_ in scored["pc_gap"][mid]["coconut"]]
            if math.isfinite(m):
                a, b = np.searchsorted(cmass, [m * (1 - 1e-5), m * (1 + 1e-5)])
                smis += cand["smiles"].slice(int(a), int(b) - int(a)).to_pylist()
            win[mid] = smis
        allsmi = sorted({s for v in win.values() for s in v if s not in key_cache})
        comps = dict(zip(allsmi, pool.map(_comp, allsmi, chunksize=256)))
        same = sorted({s for mid, v in win.items() for s in v if s in comps and comps[s] is not None and comps[s] == acomp[mid]})
        kpath = os.path.join(CACHE, "official_keys.json")
        okeys = json.load(open(kpath)) if os.path.exists(kpath) else {}
        todo = [s for s in same if s not in okeys]
        log(f"official keys for {len(todo):,} same-composition window candidates")
        okeys.update(zip(todo, pool.map(_official, todo, chunksize=8)))
        json.dump(okeys, open(kpath, "w"))
    del cand
    reach_official = {mid for mid, v in win.items() if any(key_cache.get(s, okeys.get(s)) == mid for s in v)}
    pops = {"C3": [], "C2p": [], "C3_excluded_low_np": [], "reachable_by_official_key_only": []}
    for mid in gap["scoring_ik14"]:
        fast_hit = bool(iks[mid] & in_pc)
        if fast_hit:
            pops["C2p"].append(mid)
        elif mid in reach_official:
            pops["reachable_by_official_key_only"].append(mid)
        elif ans_np[mid] < -0.5:
            pops["C3_excluded_low_np"].append(mid)
        else:
            pops["C3"].append(mid)
    pops["C2c"] = sorted(scored["rare_np_class2"])
    res["populations"] = {k: len(v) for k, v in pops.items()}
    log("populations " + json.dumps(res["populations"]))

    # ---- 3. structural relation to neighbours ----------------------------------------------------------------
    rare = qsets["rare_np_class2"].answers
    smi_of = {**ans_smi, **rare}
    jobs, owners = [], []
    for pop in ("C3", "C2p", "C2c"):
        s = "rare_np_class2" if pop == "C2c" else "pc_gap"
        for mid in pops[pop]:
            jobs.append((smi_of[mid], [x[1] for x in scored[s][mid]["nb_struct"]]))
            owners.append((pop, s, mid))
    with Pool(args.workers) as pool:
        meas = pool.map(_measure, jobs, chunksize=4)
    log("structural measures done")

    rows = []
    for (pop, s, mid), mm in zip(owners, meas):
        d = scored[s][mid]
        top1 = float(d["nb"][1][0]) if len(d["nb"][1]) else 0.0
        rows.append({"population": pop, "scoring_ik14": mid, "top1_spectral": round(top1, 4),
                     "tanimoto_max": round(mm["tanimoto_max"], 4) if mm else "", "edit_min": mm["edit_min"] if mm else "",
                     "edit_timeouts": mm["edit_timeouts"] if mm else "", "substructure": mm["substructure"] if mm else "",
                     "transforms": ";".join(mm["transforms"]) if mm else "", "n_neighbours": len(d["nb_struct"])})
    with open(os.path.join(HERE, "per_molecule.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summ = {}
    for pop in ("C3", "C2p", "C2c"):
        r = [x for x in rows if x["population"] == pop and x["edit_min"] != ""]
        n = len(r)
        if not n:
            continue
        e = np.array([x["edit_min"] for x in r])
        small = [x for x in r if x["edit_min"] <= 4]
        tcount = {}
        for x in r:
            for t in filter(None, x["transforms"].split(";")):
                tcount[t] = tcount.get(t, 0) + 1
        summ[pop] = {
            "n": n, "tanimoto_max_median": float(np.median([x["tanimoto_max"] for x in r])),
            "tanimoto_max_ge_0.7": round(np.mean([x["tanimoto_max"] >= 0.7 for x in r]), 4),
            "top1_spectral_median": float(np.median([x["top1_spectral"] for x in r])),
            "edit_min_quantiles_25_50_75": [float(q) for q in np.percentile(e, [25, 50, 75])],
            "share_edit_le_2": round(float(np.mean(e <= 2)), 4), "share_edit_le_4": round(float(np.mean(e <= 4)), 4),
            "share_edit_le_8": round(float(np.mean(e <= 8)), 4),
            "share_substructure_relation": round(np.mean([bool(x["substructure"]) for x in r]), 4),
            "share_any_listed_transform": round(np.mean([bool(x["transforms"]) for x in r]), 4),
            "share_small_edit_with_listed_transform": round(sum(bool(x["transforms"]) for x in small) / n, 4),
            "molecules_with_mcs_timeouts": sum(1 for x in r if x["edit_timeouts"]),
            "top_transforms": dict(sorted(tcount.items(), key=lambda kv: -kv[1])[:8]),
        }
    res["structure"] = summ
    c3 = summ.get("C3", {})
    small, with_t = c3.get("share_edit_le_4", 0), c3.get("share_small_edit_with_listed_transform", 0)
    res["decision"] = {"C3_small_edit_share": small, "C3_small_edit_with_transform_share": with_t,
                       "verdict": ("build" if small >= 0.30 and with_t >= small / 2 else
                                   "reject" if small < 0.10 else "marginal")}

    # ---- 4. leaderboard mixture (Q1) -------------------------------------------------------------------------
    lb = {"sub001": 0.144, "sub002": 0.237, "sub003": 0.225}
    out = []
    for mrr1 in (0.6, 0.75, 0.9):           # hidden class-1 MRR (sub001 system)
        c1 = lb["sub001"] / mrr1
        for mrr2 in (0.3, 0.4):             # hidden COCONUT class-2 MRR (sub002 system)
            c2c = (lb["sub002"] - c1 * (mrr1 - 0.02)) / mrr2   # sub002 costs ~0.02 MRR on class 1 (exp05)
            out.append({"mrr1": mrr1, "mrr2": mrr2, "c1": round(c1, 3), "c2c": round(c2c, 3),
                        "rest_unreachable_or_misranked": round(1 - c1 - c2c, 3)})
    res["leaderboard_mixture"] = out
    res["runtime_seconds"] = round(time.time() - t0, 1)
    res["peak_memory_mb"] = round(peak_memory_mb(), 1)
    res["versions"] = {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__}
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
    log("decision " + json.dumps(res["decision"]))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
