"""exp20: PubChem (NP >= 1) candidates added to the exp18 learned reranker, against sub006. See config.json (pre-registered,
sha256 1003f44c...).

Run from the project root:  .venv/Scripts/python experiments/exp20/run.py [--workers 4] [--sets-only]
Caches (git-ignored) in data/processed/exp20/. Writes experiments/exp20/{sets.json, cv.json, model.json, results.json,
per_molecule.csv}; the log goes to stdout (redirect to experiments/exp20/run.log).
Stages are cached (hash sidecars), so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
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
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "exp05"))
CFG = json.load(open(os.path.join(HERE, "config.json")))
SEED = CFG["seed"]
CACHE = "data/processed/exp20"
TRAIN, ASSETS = "data/raw/train.parquet", "data/processed/submission_bundle_v2"
PUBCHEM_V3 = "data/processed/submission_bundle_v3/pubchem.parquet"
PC_NP1 = os.path.join(CACHE, "pubchem_np1.parquet")
NP_MIN = 1.0
LAM = 1.5
L2S = [1.0, 10.0, 100.0, 1000.0]
TEST_ADDUCTS = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"}
C1_SETS = {"TR1", "G1", "E1", "E4", "E7", "np_class1", "e180_class1"}
C2P_SETS = {"TRPa_P050", "TRPb_P070", "E5_P050", "E5_P070"}
TRAIN_SETS = ["TR2a_P050", "TR2b_P070", "T_P050", "E2_P050", "E2_P070", "E3_P050", "E3_P070", "TR1", "G1", "E1", "E4",
              "TRPa_P050", "TRPb_P070"]
EVAL = ["E5_P050", "E5_P070", "E6_P050", "E6_P070", "E7", "np_class1", "e180_class1"]


def h(s: str) -> int:
    return int.from_bytes(hashlib.sha1(s.encode()).digest()[:8], "big")


def sha_file(p):
    d = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            d.update(b)
    return d.hexdigest()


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


def _frag_e5(smi):
    """casmi.fragments.fragment_masses as int32 mass x 1e5 (the fragments_v1 encoding; round trip asserted)."""
    from casmi.fragments import fragment_masses
    m = np.asarray(fragment_masses(smi), dtype=np.float64)
    e5 = np.round(m * 1e5).astype(np.int64)
    if not np.array_equal(e5 / 1e5, m) or (e5.size and (e5.max() >= 2**31 or e5.min() < 0)):
        raise ValueError(f"fragment mass encoding not exact for {smi}")
    return e5.astype(np.int32)


def rr(r):
    return 1.0 / r if r and r <= 25 else 0.0


def build_pubchem_np1(log):
    """Rows of the sub003 PubChem asset with np_score >= 1, same columns and order (deterministic; the deployment asset if adopted)."""
    side = PC_NP1 + ".source_sha256"
    src_sha = sha_file(PUBCHEM_V3)
    if os.path.exists(PC_NP1) and os.path.exists(side) and open(side).read().strip() == src_sha:
        return
    f = pq.ParquetFile(PUBCHEM_V3)
    tmp = PC_NP1 + ".tmp"
    w = None
    n = 0
    for g in range(f.num_row_groups):
        t = f.read_row_group(g)
        t = t.filter(pc.greater_equal(t["np_score"], pa.scalar(NP_MIN, pa.float32())))
        if w is None:
            w = pq.ParquetWriter(tmp, t.schema)
        w.write_table(t, row_group_size=250_000)
        n += t.num_rows
    w.close()
    os.replace(tmp, PC_NP1)
    open(side, "w").write(src_sha)
    log(f"pubchem_np1: {n:,} rows written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sets-only", action="store_true")
    args = ap.parse_args()
    import rdkit
    from casmi.evaluation import peak_memory_mb
    from casmi.fragrank import FragmentAsset, query_spectra
    from casmi.learnrank import load_model, rerank_model
    from casmi.pipeline2 import MAX_GUESSES, _POP, _fp_matrix, _h, Config, load_external, score_candidates, score_external
    from casmi.rerank_features import FEATURES, FEATURES_PC, PairwiseLogistic, candidate_features, combine_pc, pubchem_rows
    from casmi.splits import load_query_set
    from run import query_table  # exp05 helper

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    res = {"config_sha256": hashlib.sha256(open(os.path.join(HERE, "config.json"), "rb").read()).hexdigest()}
    log(f"config sha256 {res['config_sha256']}")

    # ---- PubChem NP >= 1 ----------------------------------------------------------------------------------------
    build_pubchem_np1(log)
    ext = load_external(PC_NP1)
    res["pubchem"] = {"rows": int(len(ext["ext_mass"])), "sha256": sha_file(PC_NP1), "np_min": float(ext["ext_np"].min())}
    assert res["pubchem"]["np_min"] >= NP_MIN
    pc_fast = set(ext["ext_fast"].to_pylist())
    log(f"pubchem NP>=1: {res['pubchem']['rows']:,} rows, {len(pc_fast):,} distinct fast keys")

    # ---- pools ----------------------------------------------------------------------------------------------
    folds = pq.read_table("data/processed/splits_v5/molecule_folds.parquet", columns=["scoring_ik14", "np_score", "mass"]).to_pydict()
    nps, mass = dict(zip(folds["scoring_ik14"], folds["np_score"])), dict(zip(folds["scoring_ik14"], folds["mass"]))
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles"]).to_pydict()
    rep = dict(zip(mol["scoring_ik14"], mol["rep_smiles"]))
    used = set(pq.read_table("data/processed/splits_v5/query_molecules.parquet", columns=["scoring_ik14"])["scoring_ik14"].to_pylist())
    e15 = json.load(open("experiments/exp15/populations.json"))
    used |= set(e15["A_np"]["answers"]) | set(e15["B_e180"]["answers"])
    t16 = json.load(open("experiments/exp16/tuning_set.json"))
    s16b = json.load(open("experiments/exp16b/sets.json"))
    s18 = json.load(open("experiments/exp18/sets.json"))
    prev = {"T": t16["answers"], "G1": s16b["G1"]["answers"], "E1": s16b["E1"]["answers"], "E2": s16b["E2"]["answers"],
            **{n: s18[n]["answers"] for n in ("E3", "E4", "TR2a", "TR2b", "TR1")}}
    prev_all = set().union(*map(set, prev.values()))
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    del st
    coco = set(pq.read_table(f"{ASSETS}/coconut.parquet", columns=["fast_ik14"])["fast_ik14"].to_pylist())
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14", "ingest_lib", "is_timstof", "adduct",
                                                                     "precursor_error_ppm"]).to_pydict()
    rows_lib, row_key = {}, {}
    for r, k, l, t, a, e in zip(sm["row_id"], sm["scoring_ik14"], sm["ingest_lib"], sm["is_timstof"], sm["adduct"], sm["precursor_error_ppm"]):
        row_key[r] = k
        if (not t) and a in TEST_ADDUCTS and not l.startswith("enveda") and (e is None or math.isnan(e) or abs(e) <= 20):
            rows_lib.setdefault(k, {}).setdefault(l, []).append(r)
    del sm
    base = sorted(k for k in rows_lib if k not in used and k not in prev_all and nps.get(k, -9) >= 1.0 and 157 <= mass.get(k, 0) <= 1159)
    in_coco = lambda k: bool(iks.get(k, set()) & coco)
    pc_only = lambda k: (not in_coco(k)) and bool(iks.get(k, set()) & pc_fast)
    log(f"base pool {len(base):,}; COCONUT {sum(map(in_coco, base)):,}; PubChem-only {sum(map(pc_only, base)):,}")

    # ---- proximity ---------------------------------------------------------------------------------------------
    smap = pq.read_table(f"{ASSETS}/structure_map.parquet", columns=["scoring_ik14", "fp"])
    s_key = smap["scoring_ik14"].to_pylist()
    fp = _fp_matrix(smap["fp"])
    del smap
    nbits = _POP[fp].sum(axis=1).astype(np.float64)
    keys_u, code = np.unique(np.array(s_key, dtype=object), return_inverse=True)
    rows_of = {}
    for i, k in enumerate(s_key):
        rows_of.setdefault(k, []).append(i)
    ppath = os.path.join(CACHE, "proximity.pkl")
    prox = pickle.load(open("data/processed/exp16b/proximity.pkl", "rb"))
    prox.update(pickle.load(open("data/processed/exp18/proximity.pkl", "rb")))
    if os.path.exists(ppath):
        prox.update(pickle.load(open(ppath, "rb")))

    def relatives(k, t):
        if k not in prox:
            best = np.zeros(len(s_key))
            for i in rows_of.get(k, []):
                a = fp[i]
                inter = _POP[np.bitwise_and(fp, a)].sum(axis=1).astype(np.float64)
                best = np.maximum(best, inter / np.maximum(nbits + float(_POP[a].sum()) - inter, 1))
            pk = np.zeros(len(keys_u))
            np.maximum.at(pk, code, best)
            pk[np.searchsorted(keys_u, k)] = -1.0
            sel = np.flatnonzero(pk >= 0.45)
            prox[k] = (list(zip(keys_u[sel].tolist(), pk[sel].tolist())), float(np.max(pk)))
        return {kk for kk, v in prox[k][0] if v >= t}

    def block(keys):
        out = set(keys)
        for k in sorted(keys):
            out |= relatives(k, 0.5)
        return out
    B0 = block(prev_all)
    pickle.dump(prox, open(ppath, "wb"))
    log(f"blocked by previous families (T, G1, E1, E2, E3, E4, TR2a, TR2b, TR1): {len(B0):,} keys")

    def class1_set(cands, salt, n):
        sel = sorted(sorted(cands, key=lambda k: h(f"{SEED}:{salt}:{k}"))[:n])
        rows = {}
        for k in sel:
            lib = sorted(rows_lib[k], key=lambda l: h(f"{SEED}:exp16b_lib:{k}:{l}"))[0]
            for r in sorted(rows_lib[k][lib], key=lambda r: h(f"{SEED}:exp16b_rows:{r}"))[:16]:
                rows[r] = k
        return {"answers": sel, "rows": rows}

    def class2_set(cands, salt, n):
        sel = sorted(sorted(cands, key=lambda k: h(f"{SEED}:{salt}:{k}"))[:n])
        rows = {r: k for k in sel for r in sorted([r for l in rows_lib[k].values() for r in l],
                                                  key=lambda r: h(f"{SEED}:{salt}_rows:{r}"))[:16]}
        return {"answers": sel, "rows": rows}

    E5 = class2_set([k for k in base if pc_only(k) and k not in B0], "exp20_e5", 300)
    E6 = class2_set([k for k in base if in_coco(k) and k not in B0 and k not in E5["answers"]], "exp20_e6", 300)
    taken = set(E5["answers"]) | set(E6["answers"])
    E7 = class1_set([k for k in base if len(rows_lib[k]) >= 2 and k not in B0 and k not in taken], "exp20_e7", 300)
    B1 = block(set(E5["answers"]) | set(E6["answers"]) | set(E7["answers"]))
    poolp = [k for k in base if pc_only(k) and k not in B1]
    TRPa = class2_set(poolp, "exp20_trpa", 600)
    TRPb = class2_set([k for k in poolp if k not in TRPa["answers"]], "exp20_trpb", 600)
    pickle.dump(prox, open(ppath, "wb"))
    news = {"E5": E5, "E6": E6, "E7": E7, "TRPa": TRPa, "TRPb": TRPb}
    json.dump({n: {"answers": S["answers"], "query_rows": sorted(S["rows"])} for n, S in news.items()}, open(os.path.join(HERE, "sets.json"), "w"))
    res["sets"] = {n: {"molecules": len(S["answers"]), "queries": len(S["rows"])} for n, S in news.items()}
    res["pool_sizes"] = {"pubchem_only_unblocked_B0": sum(1 for k in base if pc_only(k) and k not in B0),
                         "pubchem_only_for_training_after_B1": len(poolp)}
    allnew = set().union(*(set(S["answers"]) for S in news.values()))
    res["disjointness"] = {"E5_E6_E7_vs_prev_families": not ((set(E5["answers"]) | set(E6["answers"]) | set(E7["answers"])) & B0),
                           "TRP_vs_E5_E6_E7_families": not ((set(TRPa["answers"]) | set(TRPb["answers"])) & B1),
                           "new_sets_pairwise_disjoint": len(allnew) == sum(len(S["answers"]) for S in news.values()),
                           "E5_TRP_all_pubchem_only": all(pc_only(k) for k in E5["answers"] + TRPa["answers"] + TRPb["answers"]),
                           "E6_all_in_coconut": all(in_coco(k) for k in E6["answers"]),
                           "blocked_keys_B0": len(B0), "blocked_keys_B1": len(B1)}
    log(f"sets {json.dumps(res['sets'])} pools {json.dumps(res['pool_sizes'])} disjoint {json.dumps(res['disjointness'])}")
    if args.sets_only:
        json.dump(res, open(os.path.join(CACHE, "sets_only_results.json"), "w"), indent=2, default=str)
        return

    # ---- masked scoring ---------------------------------------------------------------------------------------
    def scored(name, rows, mask_fn, sha):
        p = os.path.join(CACHE, f"scored_{name}.pkl")
        side = p + ".mask_sha256"
        if os.path.exists(p) and (not os.path.exists(side) or open(side).read().strip() != sha):
            os.replace(p, p + ".superseded")
        if not os.path.exists(p):
            test = query_table(np.array(sorted(rows), dtype=np.int64), rows)
            sc = score_candidates(test, TRAIN, ASSETS, Config(), reference_row_mask=mask_fn, log=lambda s: print(f"    {name} {s}", flush=True))
            pickle.dump(sc, open(p + ".tmp", "wb"))
            os.replace(p + ".tmp", p)
            open(side, "w").write(sha)
        return pickle.load(open(p, "rb"))

    def key_mask(keys):
        exa = pa.array(sorted(keys), pa.string())
        return (lambda row_id, ks, exa=exa: ~pc.is_in(ks, value_set=exa).to_numpy(zero_copy_only=False)), \
            hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()

    def row_mask(rows):
        exr = pa.array(sorted(rows), pa.int64())
        return (lambda row_id, ks, exr=exr: ~pc.is_in(pa.array(row_id), value_set=exr).to_numpy(zero_copy_only=False)), \
            hashlib.sha256(("rows:" + ",".join(map(str, sorted(rows)))).encode()).hexdigest()
    S, leak = {}, {}
    for name, sset, t in (("TRPa_P050", TRPa, 0.5), ("TRPb_P070", TRPb, 0.7), ("E5_P050", E5, 0.5), ("E5_P070", E5, 0.7),
                          ("E6_P050", E6, 0.5), ("E6_P070", E6, 0.7)):
        ex = set(sset["answers"])
        for k in sset["answers"]:
            ex |= relatives(k, t)
        m, sha = key_mask(ex)
        sc = scored(name, sset["rows"], m, sha)
        S[name] = (sc, sset["rows"])
        leak[name] = {"excluded_keys": len(ex), "excluded_in_neighbours": sum(1 for d in sc.values() for kk, _ in d["nb_struct"] if kk in ex),
                      "excluded_in_training_candidates": sum(1 for d in sc.values() for c in d["train"] if c[0] in ex)}
        log(f"scored {name}: {len(sc)} molecules; leakage {json.dumps(leak[name])}")
    pickle.dump(prox, open(ppath, "wb"))
    m, sha = row_mask(E7["rows"])
    S["E7"] = (scored("E7", E7["rows"], m, sha), E7["rows"])
    del fp, nbits, code, keys_u, rows_of
    S["T_P050"] = (pickle.load(open("data/processed/exp16/scored_T_P050.pkl", "rb")), {r: row_key[r] for r in t16["query_rows"]})
    for n in ("E2_P050", "E2_P070"):
        S[n] = (pickle.load(open(f"data/processed/exp16b/scored_{n}.pkl", "rb")), {r: row_key[r] for r in s16b["E2"]["query_rows"]})
    for n in ("G1", "E1"):
        S[n] = (pickle.load(open(f"data/processed/exp16b/scored_{n}.pkl", "rb")), {r: row_key[r] for r in s16b[n]["query_rows"]})
    for n, sname in (("TR2a_P050", "TR2a"), ("TR2b_P070", "TR2b"), ("E3_P050", "E3"), ("E3_P070", "E3"), ("TR1", "TR1"), ("E4", "E4")):
        S[n] = (pickle.load(open(f"data/processed/exp18/scored_{n}.pkl", "rb")), {r: row_key[r] for r in s18[sname]["query_rows"]})
    for g, p in (("np_class1", "data/processed/exp12/scored_np_class1.pkl"), ("e180_class1", "data/processed/exp12/scored_e180_class1.pkl")):
        q = load_query_set(g, "v5")
        S[g] = (pickle.load(open(p, "rb")), dict(zip(q.queries["row_id"].to_pylist(), q.queries["scoring_ik14"].to_pylist())))
    res["leakage"] = leak
    log("scored " + json.dumps({n: len(v[0]) for n, v in S.items()}))

    # ---- PubChem candidates (score_external, unchanged) ---------------------------------------------------------------
    EXT = {}
    for n, (sc, _) in S.items():
        p = os.path.join(CACHE, f"pubchem_{n}.pkl")
        tag = res["pubchem"]["sha256"] + ":" + hashlib.sha256(pickle.dumps(sorted((k, d["mass"]) for k, d in sc.items()))).hexdigest()
        if os.path.exists(p) and os.path.exists(p + ".tag") and open(p + ".tag").read().strip() == tag:
            EXT[n] = pickle.load(open(p, "rb"))
        else:
            EXT[n] = score_external(sc, **ext)
            pickle.dump(EXT[n], open(p + ".tmp", "wb"))
            os.replace(p + ".tmp", p)
            open(p + ".tag", "w").write(tag)
    del ext
    res["pubchem_candidates_per_query"] = {n: round(float(np.mean([len(v) for v in e.values()])), 1) for n, e in EXT.items()}
    log("pubchem candidates per query " + json.dumps(res["pubchem_candidates_per_query"]))

    # ---- PubChem fragments (same function, cached by SMILES) ------------------------------------------------------------
    fpath = os.path.join(CACHE, "pc_fragments.pkl")
    pcf = pickle.load(open(fpath, "rb")) if os.path.exists(fpath) else {}
    need = sorted({smi for e in EXT.values() for lst in e.values() for _, smi, _, _, _ in lst} - set(pcf))
    log(f"pubchem fragments: {len(pcf):,} cached, {len(need):,} to compute")
    with Pool(args.workers) as pool:
        for i in range(0, len(need), 50_000):
            chunk = need[i:i + 50_000]
            pcf.update(zip(chunk, pool.map(_frag_e5, chunk, chunksize=200)))
            pickle.dump(pcf, open(fpath + ".tmp", "wb"))
            os.replace(fpath + ".tmp", fpath)
            log(f"  fragments {min(i + 50_000, len(need)):,}/{len(need):,}")
    pc_masses = lambda smi: pcf[smi].astype(np.int64) / 1e5
    res["pubchem_structures_fragmented"] = len(pcf)

    # ---- features ---------------------------------------------------------------------------------------------
    A = FragmentAsset("data/processed/fragments_v1")
    f18 = pickle.load(open("data/processed/exp18/features.pkl", "rb"))
    specs, F = {}, {}
    for n, (sc, rows) in S.items():
        p = os.path.join(CACHE, f"features_{n}.pkl")
        rs = sorted(rows)
        qt = query_table(np.array(rs, dtype=np.int64), {r: rows[r] for r in rs})
        specs[n] = query_spectra(qt, Config())
        del qt
        if os.path.exists(p):
            F[n] = pickle.load(open(p, "rb"))
            continue
        out = {}
        for mid, d in sc.items():
            sp = specs[n].get(mid, [])
            if n in f18:
                items_b, X11 = f18[n][mid]
            else:
                items_b, X11 = candidate_features(d, sp, A.masses, LAM)
            items_p, R = pubchem_rows(EXT[n].get(mid, []), sp, pc_masses, LAM)
            items, X = combine_pc(items_b, X11, items_p, R)
            out[mid] = (items, X, len(items_b), X11)
        pickle.dump(out, open(p + ".tmp", "wb"))
        os.replace(p + ".tmp", p)
        F[n] = out
        log(f"features {n}: {len(out)} queries, mean candidates {np.mean([len(v[0]) for v in out.values()]):.1f}")
    del f18

    def positive(items, mid):
        for i, (_, _, kind, ident, _) in enumerate(items):
            if (kind == "train" and ident == mid) or (kind != "train" and ident in iks.get(mid, ())):
                return i
        return None

    def order_of(items, scores):
        return sorted(range(len(items)), key=lambda i: (-scores[i], items[i][1], _h(items[i][3], SEED)))

    def keyrank(items, mid, scores):
        p = positive(items, mid)
        return None if p is None else order_of(items, scores).index(p) + 1

    def ranked_list(n, mid, items, scores):
        d = S[n][0][mid]
        out = [(items[i][2], items[i][3], items[i][4]) for i in order_of(items, scores)[:MAX_GUESSES]]
        have = {x[1] for x in out}
        for k, smi in d["pad"]:
            if len(out) >= MAX_GUESSES:
                break
            if k not in have:
                have.add(k)
                out.append(("train", k, smi))
        return out

    m18 = load_model("experiments/exp18/model.json")
    sc18 = lambda X11: m18.score(X11) if len(X11) else np.zeros(0)
    cls = lambda n: "c1" if n in C1_SETS else ("c2p" if n in C2P_SETS else "c2c")

    # ---- cross-validated selection ---------------------------------------------------------------------------------
    tq = [(n, mid) for n in TRAIN_SETS for mid in sorted(F[n])]
    fold = {q: h(f"{SEED}:exp20_fold:{q[1]}") % 5 for q in tq}
    pos = {q: positive(F[q[0]][q[1]][0], q[1]) for q in tq}
    res["training_queries"] = {"total": len(tq), "with_positive": sum(v is not None for v in pos.values()),
                               "by_class": {c: sum(1 for q in tq if cls(q[0]) == c) for c in ("c1", "c2c", "c2p")}}
    log("training queries " + json.dumps(res["training_queries"]))
    base_rr = {}
    for q in tq:
        items, X, nb, X11 = F[q[0]][q[1]]
        base_rr[q] = rr(keyrank(items[:nb], q[1], sc18(X11)))
    cv = {}
    for l2 in L2S:
        rr_m = {}
        for f in range(5):
            trn = [(F[n][m][1], pos[(n, m)]) for n, m in tq if fold[(n, m)] != f and pos[(n, m)] is not None and len(F[n][m][1]) > 1]
            model = PairwiseLogistic(l2, FEATURES_PC).fit(trn)
            for q in tq:
                if fold[q] == f:
                    X = F[q[0]][q[1]][1]
                    rr_m[q] = rr(keyrank(F[q[0]][q[1]][0], q[1], model.score(X) if len(X) else np.zeros(0)))
        row = {}
        for c in ("c1", "c2c", "c2p"):
            qs = [q for q in tq if cls(q[0]) == c]
            row[f"cv_{c}_mrr"] = float(np.mean([rr_m[q] for q in qs]))
            row[f"sub006_{c}_mrr"] = float(np.mean([base_rr[q] for q in qs]))
        c2 = [q for q in tq if cls(q[0]) != "c1"]
        row["cv_c2_all_mrr"] = float(np.mean([rr_m[q] for q in c2]))
        row["sub006_c2_all_mrr"] = float(np.mean([base_rr[q] for q in c2]))
        cv[str(l2)] = row
        log(f"CV l2={l2}: {json.dumps({k: round(v, 4) for k, v in row.items()})}")
    json.dump(cv, open(os.path.join(HERE, "cv.json"), "w"), indent=2)
    res["cv"] = cv
    qual = [l2 for l2 in L2S if cv[str(l2)]["cv_c1_mrr"] >= cv[str(l2)]["sub006_c1_mrr"] - 0.01
            and cv[str(l2)]["cv_c2c_mrr"] >= cv[str(l2)]["sub006_c2c_mrr"] - 0.01]
    res["qualifying_l2"] = qual
    if not qual:
        res["decision"] = {"rule_met": False, "reason": "no L2 strength passes the class-1 / COCONUT-class-2 CV guards (null result)"}
        json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
        log("null: no qualifying L2")
        return
    sel = max(qual, key=lambda l2: (cv[str(l2)]["cv_c2_all_mrr"], l2))
    res["selected_l2"] = sel
    model = PairwiseLogistic(sel, FEATURES_PC).fit([(F[n][m][1], pos[(n, m)]) for n, m in tq
                                                    if pos[(n, m)] is not None and len(F[n][m][1]) > 1])
    json.dump(model.to_dict(), open(os.path.join(HERE, "model.json"), "w"), indent=2)
    res["model"] = {"l2": sel, "weights": dict(zip(FEATURES_PC, [round(x, 4) for x in model.w]))}
    log(f"selected l2={sel}; weights {json.dumps(res['model']['weights'])}")

    # ---- evaluation (official-key matching) ---------------------------------------------------------------------
    M = {}
    res["sub006_equals_deployed_rerank_model"] = {}
    for n in EVAL:
        M[(n, "sub006")], M[(n, "model")] = {}, {}
        for mid, (items, X, nb, X11) in F[n].items():
            M[(n, "sub006")][mid] = ranked_list(n, mid, items[:nb], sc18(X11))
            M[(n, "model")][mid] = ranked_list(n, mid, items, model.score(X) if len(X) else np.zeros(0))
        ref = rerank_model(S[n][0], specs[n], A, LAM, m18, SEED)
        res["sub006_equals_deployed_rerank_model"][n] = all(ref[m] == M[(n, "sub006")][m] for m in ref)
    log("sub006 baseline == deployed rerank_model: " + json.dumps(res["sub006_equals_deployed_rerank_model"]))
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okp = os.path.join(CACHE, "official_keys.json")
    okeys = {}
    for p in ("data/processed/exp12/official_keys.json", "data/processed/exp14/official_keys.json", "data/processed/exp15/official_keys.json",
              "data/processed/exp16/official_keys.json", "data/processed/exp16b/official_keys.json", "data/processed/exp18/official_keys.json",
              "data/processed/exp10/official_keys.json", okp):
        if os.path.exists(p):
            okeys.update(json.load(open(p)))
    ans = {mid: rep.get(mid) for n in EVAL for mid in F[n]}
    with Pool(args.workers) as pool:
        acomp = dict(zip(ans, pool.map(_comp, list(ans.values()))))
        cand = sorted({smi for mm in M.values() for lst in mm.values() for kind, _, smi in lst
                       if kind != "train" and smi not in key_cache and smi not in okeys})
        cc = dict(zip(cand, pool.map(_comp, cand, chunksize=64)))
        need = sorted({smi for (n, _), mm in M.items() for mid, lst in mm.items() for kind, _, smi in lst
                       if smi in cc and cc[smi] is not None and cc[smi] == acomp[mid]})
        okeys.update(zip(need, pool.map(_official, need, chunksize=8)))
    json.dump(okeys, open(okp, "w"))
    log(f"official keys computed for {len(need):,} same-composition candidates")

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None
    table, rows_out = {}, []
    for n in EVAL:
        mids = sorted(F[n])
        a = np.array([rr(rank(M[(n, "sub006")][m], m)) for m in mids])
        b = np.array([rr(rank(M[(n, "model")][m], m)) for m in mids])
        d = b - a
        table[n] = {"sub006": round(float(a.mean()), 4), "model": round(float(b.mean()), 4), "gain": round(float(d.mean()), 4),
                    "se": round(float(d.std(ddof=1) / math.sqrt(len(d))), 4), "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
                    "rank1_sub006": int(sum(rank(M[(n, "sub006")][m], m) == 1 for m in mids)),
                    "rank1_model": int(sum(rank(M[(n, "model")][m], m) == 1 for m in mids)),
                    "answer_in_pool": int(sum(positive(F[n][m][0], m) is not None for m in mids)),
                    "mean_pubchem_in_top25": round(float(np.mean([sum(k == "pubchem" for k, _, _ in M[(n, "model")][m]) for m in mids])), 2)}
        for m in mids:
            rows_out.append([n, m, rank(M[(n, "sub006")][m], m) or "", rank(M[(n, "model")][m], m) or ""])
        log(f"{n}: {json.dumps(table[n])}")
    res["results"] = table
    t_ = table
    dec = {"E5_P050_gain": t_["E5_P050"]["gain"], "E5_P050_se": t_["E5_P050"]["se"],
           "c1_E5_P050_gain_gt_2se": t_["E5_P050"]["gain"] > 2 * t_["E5_P050"]["se"],
           "losses_coconut_c2": {n: -t_[n]["gain"] for n in ("E6_P050", "E6_P070")},
           "losses_class1": {n: -t_[n]["gain"] for n in ("E7", "np_class1", "e180_class1")}}
    dec["c2_E6_losses_le_0.01"] = all(v <= 0.01 for v in dec["losses_coconut_c2"].values())
    dec["c3_class1_losses_le_0.01"] = all(v <= 0.01 for v in dec["losses_class1"].values())
    dec["rule_met"] = bool(dec["c1_E5_P050_gain_gt_2se"] and dec["c2_E6_losses_le_0.01"] and dec["c3_class1_losses_le_0.01"])
    res["decision"] = dec
    # descriptive only: exp15 post-hoc shares (class 1 0.16, COCONUT class 2 0.25), PubChem-only share s, the rest unreached
    res["mixture_descriptive"] = {str(s): round(0.16 * t_["np_class1"]["gain"] + 0.25 * t_["E6_P050"]["gain"] + s * t_["E5_P050"]["gain"], 4)
                                  for s in (0.0, 0.05, 0.10)}
    log(f"decision {json.dumps(dec)}; mixture (descriptive) {json.dumps(res['mixture_descriptive'])}")
    with open(os.path.join(HERE, "per_molecule.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "scoring_ik14", "rank_sub006", "rank_model"])
        w.writerows(rows_out)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    res["peak_memory_mb"] = round(peak_memory_mb(), 1)
    res["versions"] = {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__, "numpy": np.__version__}
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
    log("done")


if __name__ == "__main__":
    main()
