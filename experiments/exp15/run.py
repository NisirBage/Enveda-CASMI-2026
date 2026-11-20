"""exp15: proximity-stratified timsTOF validation. See config.json (pre-registered, sha256 503572bf...).

Run from the project root:  python experiments/exp15/run.py [--workers 6]
Caches (git-ignored) in data/processed/exp15/. Writes experiments/exp15/{populations.json, results.json, per_molecule.csv, run.log}.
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
SEED = CFG["seed"]
CACHE = "data/processed/exp15"
TRAIN, ASSETS = "data/raw/train.parquet", "data/processed/submission_bundle_v2"
LAM = 1.5
TEST_ADDUCTS = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"}
VARIANTS = {"P100": None, "P070": 0.7, "P050": 0.5}
SYS = ["sub001", "sub002", "sub003", "sub004"]


def h(s: str) -> int:
    return int.from_bytes(hashlib.sha1(s.encode()).digest()[:8], "big")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    import rdkit
    from casmi.evaluation import peak_memory_mb
    from casmi.generated import GeneratedAsset, generated_candidates, score_generated
    from casmi.pipeline2 import _POP, _fp_matrix, Config, load_external, merge, score_candidates, score_external
    from casmi.splits import load_query_set
    from run import query_table  # exp05 helper

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    res = {"config_sha256": hashlib.sha256(open(os.path.join(HERE, "config.json"), "rb").read()).hexdigest()}

    # ---- 1. populations ---------------------------------------------------------------------------------------
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles"]).to_pydict()
    rep = dict(zip(mol["scoring_ik14"], mol["rep_smiles"]))
    folds = pq.read_table("data/processed/splits_v5/molecule_folds.parquet", columns=["scoring_ik14", "np_score", "mass"]).to_pydict()
    nps, mass = dict(zip(folds["scoring_ik14"], folds["np_score"])), dict(zip(folds["scoring_ik14"], folds["mass"]))
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14", "ingest_lib", "is_timstof", "adduct"]).to_pydict()
    qa = load_query_set("np_class1", "v5")
    popA = {"answers": qa.answers, "rows": {r: k for r, k in zip(qa.queries["row_id"].to_pylist(), qa.queries["scoring_ik14"].to_pylist())}}
    used = set(pq.read_table("data/processed/splits_v5/query_molecules.parquet", columns=["scoring_ik14"])["scoring_ik14"].to_pylist())
    rows_e = {}
    for r, k, l, t, a in zip(sm["row_id"], sm["scoring_ik14"], sm["ingest_lib"], sm["is_timstof"], sm["adduct"]):
        if t and l == "enveda-180" and a in TEST_ADDUCTS:
            rows_e.setdefault(k, []).append(r)
    del sm
    edges = json.load(open("data/processed/splits_v5/manifest.json"))["pc_gap_sampling"]["np_bin_edges_from_np_class1"]
    elig = [k for k in rows_e if k not in used and 157 <= mass.get(k, 0) <= 1159 and np.isfinite(nps.get(k, np.nan))]
    by_bin = {}
    for k in elig:
        by_bin.setdefault(int(np.searchsorted(edges, nps[k], side="right")), []).append(k)
    selB, binsB = [], {}
    for b in range(10):
        c = sorted(by_bin.get(b, []), key=lambda k: h(f"{SEED}:fh_e180:{k}"))[:50]
        binsB[str(b)] = {"pool": len(by_bin.get(b, [])), "taken": len(c)}
        selB += c
    popB = {"answers": {k: rep[k] for k in sorted(selB)},
            "rows": {r: k for k in selB for r in sorted(rows_e[k], key=lambda r: h(f"{SEED}:fh_e180_rows:{r}"))[:16]}}
    POPS = {"A_np": popA, "B_e180": popB}
    res["populations"] = {"A_np": {"molecules": len(popA["answers"]), "query_spectra": len(popA["rows"])},
                          "B_e180": {"molecules": len(popB["answers"]), "query_spectra": len(popB["rows"]), "np_bins": binsB,
                                     "eligible_pool": len(elig)}}
    json.dump({p: {"answers": sorted(v["answers"]), "query_rows": sorted(v["rows"])} for p, v in POPS.items()},
              open(os.path.join(HERE, "populations.json"), "w"))
    log("populations " + json.dumps(res["populations"]))

    # ---- 2. structural proximity of every answer to every training structure key --------------------------------
    smap = pq.read_table(f"{ASSETS}/structure_map.parquet", columns=["scoring_ik14", "fp"])
    s_key = smap["scoring_ik14"].to_pylist()
    fp = _fp_matrix(smap["fp"])
    nbits = _POP[fp].sum(axis=1).astype(np.float64)
    keys_u, code = np.unique(np.array(s_key, dtype=object), return_inverse=True)
    rows_of = {}
    for i, k in enumerate(s_key):
        rows_of.setdefault(k, []).append(i)
    ppath = os.path.join(CACHE, "proximity_v2.pkl")  # v1 kept only the top 300 keys (truncated exclusions; see README)
    prox = pickle.load(open(ppath, "rb")) if os.path.exists(ppath) else {}
    for p, P in POPS.items():
        for k in P["answers"]:
            if k in prox:
                continue
            best = np.zeros(len(s_key))
            for i in rows_of.get(k, []):
                a = fp[i]
                inter = _POP[np.bitwise_and(fp, a)].sum(axis=1).astype(np.float64)
                best = np.maximum(best, inter / np.maximum(nbits + float(_POP[a].sum()) - inter, 1))
            per_key = np.zeros(len(keys_u))
            np.maximum.at(per_key, code, best)
            per_key[np.searchsorted(keys_u, k)] = -1.0  # the answer itself
            # every key with T >= 0.45 (so exclusions at 0.5 / 0.7 are complete), plus the top 300 for nearest-relative lookup
            sel = np.flatnonzero(per_key >= 0.45)
            top = np.argsort(-per_key)[:300]
            order = np.union1d(sel, top)
            order = order[np.argsort(-per_key[order], kind="stable")]
            prox[k] = [(keys_u[j], float(per_key[j])) for j in order]
        pickle.dump(prox, open(ppath, "wb"))
    del fp
    log("proximity done")

    # ---- 3. masked references and scoring ----------------------------------------------------------------------
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okp = os.path.join(CACHE, "official_keys.json")
    okeys = {}
    for p in ("data/processed/exp10/official_keys.json", "data/processed/exp12/official_keys.json", "data/processed/exp14/official_keys.json", okp):
        if os.path.exists(p):
            okeys.update(json.load(open(p)))
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    del st
    scored, excl, leak, nearest = {}, {}, {}, {}
    for p, P in POPS.items():
        test = None
        for v, t in VARIANTS.items():
            ex = set(P["answers"])
            if t is not None:
                for k in P["answers"]:
                    ex |= {kk for kk, tv in prox[k] if tv >= t}
            excl[(p, v)] = ex
            cpath = os.path.join(CACHE, f"scored_{p}_{v}.pkl")
            ex_sha = hashlib.sha256("\n".join(sorted(ex)).encode()).hexdigest()
            side = cpath + ".excl_sha256"
            if os.path.exists(cpath) and (not os.path.exists(side) or open(side).read().strip() != ex_sha):
                log(f"{p}/{v}: cached scores were built with a different exclusion set; rescoring")
                os.replace(cpath, cpath + ".superseded")
            if not os.path.exists(cpath):
                if test is None:
                    rid = np.array(sorted(P["rows"]), dtype=np.int64)
                    test = query_table(rid, P["rows"])
                exa = pa.array(sorted(ex), pa.string())
                import pyarrow.compute as pc
                mask = lambda row_id, keys, exa=exa: ~pc.is_in(keys, value_set=exa).to_numpy(zero_copy_only=False)
                sc = score_candidates(test, TRAIN, ASSETS, Config(), reference_row_mask=mask,
                                      log=lambda s, n=f"{p}/{v}": print(f"    {n} {s}", flush=True))
                pickle.dump(sc, open(cpath, "wb"))
                open(side, "w").write(ex_sha)
            scored[(p, v)] = pickle.load(open(cpath, "rb"))
            leak_sha = ex_sha
            sc = scored[(p, v)]
            leak[(p, v)] = {"excluded_keys": len(ex), "exclusion_set_sha256": leak_sha,
                            "molecules_scored": len(sc), "molecules_expected": len(P["answers"]),
                            "excluded_in_neighbours": sum(1 for d in sc.values() for k, _ in d["nb_struct"] if k in ex),
                            "excluded_in_training_candidates": sum(1 for d in sc.values() for c in d["train"] if c[0] in ex)}
            near = []
            for k in P["answers"]:
                nxt = next(((kk, tv) for kk, tv in prox[k] if kk not in ex), None)
                near.append(nxt[1] if nxt else prox[k][-1][1])
            nearest[(p, v)] = np.array(near)
            leak[(p, v)]["nearest_relative_max"] = float(np.max(near))
            leak[(p, v)]["nearest_relative_quartiles"] = [round(float(x), 3) for x in np.percentile(near, [25, 50, 75])]
            log(f"{p}/{v}: {json.dumps(leak[(p, v)])}")
    res["masks_and_leakage"] = {f"{p}/{v}": x for (p, v), x in leak.items()}

    # ---- 4. class variants, systems, ranks ---------------------------------------------------------------------
    ext_pc = load_external("data/processed/submission_bundle_v3/pubchem.parquet")
    G = GeneratedAsset("data/processed/generated_v1")
    st3 = json.load(open("data/processed/submission_bundle_v3/sub003_settings.json"))
    ans_all = {k: v for P in POPS.values() for k, v in P["answers"].items()}
    with Pool(args.workers) as pool:
        acomp = dict(zip(ans_all, pool.map(_comp, list(ans_all.values()))))
    def chunked(fn, items, size=20000, chunksize=64):
        out = []
        with Pool(args.workers) as pool:
            for i in range(0, len(items), size):
                out += pool.map(fn, items[i:i + size], chunksize=chunksize)
        return out

    def ensure_official(smis_by_mol):
        """Official keys for candidates with the answer's heavy-atom composition (only these can equal the answer)."""
        need = sorted({x for m, l in smis_by_mol.items() for x in l if x not in key_cache and x not in okeys})
        comps = dict(zip(need, chunked(_comp, need, chunksize=256)))
        same = sorted({x for m, l in smis_by_mol.items() for x in l if comps.get(x) is not None and comps[x] == acomp[m]})
        okeys.update(zip(same, chunked(_official, same, size=5000, chunksize=8)))
        json.dump(okeys, open(okp, "w"))
        return len(same)

    is_ans = lambda m, f, s: f in iks.get(m, ()) or key_cache.get(s, okeys.get(s)) == m
    sets = {}
    for (p, v), sc in scored.items():
        pcx = score_external(sc, **ext_pc)
        # C3, COCONUT: fast key or official key (all same-composition window candidates canonicalized; windows are small)
        n_off = ensure_official({m: [x[1] for x in d["coconut"]] for m, d in sc.items()})
        sc3 = {}
        for m, d in sc.items():
            d3 = copy.copy(d)
            bad = {f for f, x, *_ in d["coconut"] if is_ans(m, f, x)}
            d3["coconut"] = [c for c in d["coconut"] if c[0] not in bad]
            d3["exclude_fast"] = d["exclude_fast"] - bad
            sc3[m] = d3
        # C3, PubChem: fast-key removal here; official-key removal is applied to each ranked list (depth 100) in merged(),
        # which is exact for MRR@25 because candidates below rank 25 cannot change it
        pcx3 = {m: [x for x in lst if x[0] not in iks.get(m, ())] for m, lst in score_external(sc3, **ext_pc).items()}
        sets[(p, v, "C2")] = (sc, pcx)
        sets[(p, v, "C3")] = (sc3, pcx3)
        log(f"{p}/{v}: class variants (official keys for {n_off:,} COCONUT same-composition candidates)")
    log("class variants built")

    pubchem_answer_copies_removed = {}

    def merged(key, sc, pcx, system):
        if system == "sub001":
            return merge({k: dict(d, coconut=[]) for k, d in sc.items()}, LAM)
        if system == "sub002":
            return merge(sc, LAM)
        if system == "sub003":
            if key[2] == "C2":
                return merge(sc, LAM, external=pcx, ext_mu=st3["pubchem_mu"], ext_tau=st3["pubchem_tau"])
            deep = merge(sc, LAM, external=pcx, ext_mu=st3["pubchem_mu"], ext_tau=st3["pubchem_tau"], n=100)
            ensure_official({m: [x for kind, _, x in lst if kind == "external"] for m, lst in deep.items()})
            out, removed = {}, 0
            for m, lst in deep.items():
                keep = [e for e in lst if not (e[0] == "external" and key_cache.get(e[2], okeys.get(e[2])) == m)]
                removed += len(lst) - len(keep)
                if len(lst) == 100 and len(keep) < 25:
                    raise RuntimeError(f"{key} {m}: too many answer copies in the top 100")
                out[m] = keep[:25]
            pubchem_answer_copies_removed["/".join(key)] = removed
            return out
        return merge(sc, LAM, external=score_generated(sc, generated_candidates(sc, G), G), ext_mu=1.0, ext_tau=-math.inf)
    M = {(*key, s): merged(key, *val, s) for key, val in sets.items() for s in SYS}
    del ext_pc
    n_top = ensure_official({mid: [smi for kind, _, smi in lst if kind != "train"] for key, m in M.items() for mid, lst in m.items()})
    log(f"official keys for {n_top:,} same-composition top-25 candidates")

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None
    R = {key: {mid: rank(lst, mid) for mid, lst in m.items()} for key, m in M.items()}

    # ---- 5. summaries -----------------------------------------------------------------------------------------
    table, rows = {}, []
    for (p, v, c) in sets:
        mids = sorted(sets[(p, v, c)][0])
        base = np.array([rr(R[(p, v, c, "sub002")][m]) for m in mids])
        e = {}
        for s in SYS:
            x = np.array([rr(R[(p, v, c, s)][m]) for m in mids])
            d = x - base
            e[s] = {"mrr": round(float(x.mean()), 4), "recall@25": round(float(np.mean([bool(R[(p, v, c, s)][m]) for m in mids])), 4),
                    "gain_vs_sub002": round(float(d.mean()), 4), "se": round(float(d.std(ddof=1) / math.sqrt(len(d))), 4)}
        table[f"{p}/{v}/{c}"] = e
        for m in mids:
            rows.append({"population": p, "variant": v, "class": c, "scoring_ik14": m,
                         **{f"rank_{s}": R[(p, v, c, s)][m] or "" for s in SYS}})
        log(f"{p}/{v}/{c}: " + json.dumps({s: e[s]["mrr"] for s in SYS}))
    res["results"] = table
    cov = {}
    for p, P in POPS.items():
        sc = scored[(p, "P100")]
        cov[p] = {"answer_in_coconut_window": round(float(np.mean([any(is_ans(m, f, s) for f, s, *_ in sc[m]["coconut"]) for m in sc])), 3),
                  "answer_in_pubchem_window_by_fast_key": round(float(np.mean([any(x[0] in iks.get(m, ()) for x in sets[(p, "P100", "C2")][1][m]) for m in sc])), 3)}
    res["database_coverage_P100"] = cov
    res["pubchem_answer_copies_removed_in_C3_top100"] = pubchem_answer_copies_removed
    res["checks"] = {
        "no_excluded_key_in_neighbours_or_training_candidates": all(x["excluded_in_neighbours"] == 0 and x["excluded_in_training_candidates"] == 0
                                                                    for x in leak.values()),
        "all_molecules_scored": all(x["molecules_scored"] == x["molecules_expected"] for x in leak.values()),
        "nearest_relative_below_threshold": {f"{p}/{v}": (leak[(p, v)]["nearest_relative_max"] < t) for (p, v), t in
                                             ((k, VARIANTS[k[1]]) for k in leak) if t is not None},
        "C3_sub002_mrr_is_zero": {k: table[k]["sub002"]["mrr"] == 0.0 for k in table if k.endswith("/C3")},
        "C3_sub003_mrr_is_zero (answer in no database; leak test for the PubChem filter)": {k: table[k]["sub003"]["mrr"] == 0.0 for k in table if k.endswith("/C3")},
        "sub001_mrr_is_zero": {k: table[k]["sub001"]["mrr"] == 0.0 for k in table}}
    pr = {}
    for p in POPS:
        g3 = {v: table[f"{p}/{v}/C3"] for v in VARIANTS}
        pr[p] = {"H_prox_P050_gains_lt_0.02": {s: g3["P050"][s]["gain_vs_sub002"] < 0.02 for s in ("sub003", "sub004")},
                 "C3_gain_by_variant": {s: {v: g3[v][s]["gain_vs_sub002"] for v in VARIANTS} for s in ("sub003", "sub004")},
                 "H_class2_sub002_by_variant": {v: table[f"{p}/{v}/C2"]["sub002"]["mrr"] for v in VARIANTS}}
    res["predictions"] = pr
    with open(os.path.join(HERE, "per_molecule.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    res["peak_memory_mb"] = round(peak_memory_mb(), 1)
    res["versions"] = {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__}
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
    log("checks " + json.dumps(res["checks"]))
    log("done")


if __name__ == "__main__":
    main()
