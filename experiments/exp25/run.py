"""exp25: GPU-trained fingerprint models (V1/V2/V3, Rachel) as reranker features, against sub006 on the fresh E10 set. See config.json.

Run from the project root, in order:
  .venv/Scripts/python experiments/exp25/run.py --stage sets     -> experiments/exp25/sets.json, data/processed/exp25/{fp_block.json,proximity.pkl}
  .venv/Scripts/python experiments/exp25/run.py --stage score    -> data/processed/exp25/scored_E10_P0{50,70}.pkl (masked scoring)
  .venv/Scripts/python experiments/exp25/run.py --stage export   -> data/processed/exp25/hpc_rows/{train,monitor}_rows.npy (+ hpc/configs/exp25_V*.json)
  (Rachel) hpc/rachel_train_fp.sh for each variant -> copy fp_model.npz + training.json back to data/processed/exp25/V*/
  .venv/Scripts/python experiments/exp25/run.py --stage main     -> cv.json, model.json, results.json, per_molecule.csv
exp22's cleaned-spectrum store, proximity and scored caches (E8, E9) are reused read-only. Stages are cached.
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
CACHE = "data/processed/exp25"
C22 = "data/processed/exp22"
TRAIN, ASSETS = "data/raw/train.parquet", "data/processed/submission_bundle_v2"
LAM = 1.5
L2S = [1.0, 10.0, 100.0, 1000.0]
VARIANTS = ["V1_small", "V2_wide", "V3_deep"]  # order = tie-break (smaller first)
TEST_ADDUCTS = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"}
C1_SETS = {"TR1", "G1", "E1", "E4", "E7", "E9", "np_class1", "e180_class1"}
TRAIN_SETS = ["TR2a_P050", "TR2b_P070", "T_P050", "E2_P050", "E2_P070", "E3_P050", "E3_P070", "E6_P050", "E6_P070", "E8_P050", "E8_P070",
              "TR1", "G1", "E1", "E4", "E7"]
EVAL = ["E10_P050", "E10_P070", "E10_np05", "E9", "np_class1", "e180_class1"]
N_E10 = 2000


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


def load_prox():
    prox = {}
    for p in ("data/processed/exp16b/proximity.pkl", "data/processed/exp18/proximity.pkl", "data/processed/exp20/proximity.pkl",
              f"{C22}/proximity.pkl", f"{CACHE}/proximity.pkl"):
        if os.path.exists(p):
            prox.update(pickle.load(open(p, "rb")))
    return prox


# ---- stage: sets ----------------------------------------------------------------------------------------------------
def stage_sets(log):
    from casmi.pipeline2 import _POP, _fp_matrix
    if os.path.exists(os.path.join(HERE, "sets.json")):
        log("sets exist")
        return
    folds = pq.read_table("data/processed/splits_v5/molecule_folds.parquet", columns=["scoring_ik14", "np_score", "mass"]).to_pydict()
    nps, mass = dict(zip(folds["scoring_ik14"], folds["np_score"])), dict(zip(folds["scoring_ik14"], folds["mass"]))
    used = set(pq.read_table("data/processed/splits_v5/query_molecules.parquet", columns=["scoring_ik14"])["scoring_ik14"].to_pylist())
    e15 = json.load(open("experiments/exp15/populations.json"))
    used |= set(e15["A_np"]["answers"]) | set(e15["B_e180"]["answers"])
    prev = {"T": json.load(open("experiments/exp16/tuning_set.json"))["answers"]}
    for p in ("experiments/exp16b/sets.json", "experiments/exp18/sets.json", "experiments/exp20/sets.json", "experiments/exp22/sets.json"):
        for n, v in json.load(open(p)).items():
            if isinstance(v, dict) and "answers" in v:
                prev[n] = v["answers"]
    prev_all = set().union(*map(set, prev.values()))
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    del st
    coco = set(pq.read_table(f"{ASSETS}/coconut.parquet", columns=["fast_ik14"])["fast_ik14"].to_pylist())
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14", "ingest_lib", "is_timstof", "adduct",
                                                                     "precursor_error_ppm"]).to_pydict()
    rows_lib = {}
    for r, k, l, t, a, e in zip(sm["row_id"], sm["scoring_ik14"], sm["ingest_lib"], sm["is_timstof"], sm["adduct"], sm["precursor_error_ppm"]):
        if (not t) and a in TEST_ADDUCTS and not l.startswith("enveda") and (e is None or math.isnan(e) or abs(e) <= 20):
            rows_lib.setdefault(k, {}).setdefault(l, []).append(r)
    del sm
    in_coco = lambda k: bool(iks.get(k, set()) & coco)
    base = sorted(k for k in rows_lib if k not in used and k not in prev_all and nps.get(k, -9) >= 0.0 and 157 <= mass.get(k, 0) <= 1159
                  and in_coco(k))

    smap = pq.read_table(f"{ASSETS}/structure_map.parquet", columns=["scoring_ik14", "fp"])
    s_key = smap["scoring_ik14"].to_pylist()
    fp = _fp_matrix(smap["fp"])
    nbits = _POP[fp].sum(axis=1).astype(np.float64)
    keys_u, code = np.unique(np.array(s_key, dtype=object), return_inverse=True)
    rows_of = {}
    for i, k in enumerate(s_key):
        rows_of.setdefault(k, []).append(i)
    prox = load_prox()
    n_before = len(prox)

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
        for i, k in enumerate(sorted(keys)):
            out |= relatives(k, 0.5)
            if i % 2000 == 1999:
                log(f"  block: {i + 1}/{len(keys)}")
        return out

    B0 = block(prev_all)
    log(f"previous answers {len(prev_all)}; blocked {len(B0)}; proximity computed for {len(prox) - n_before} new keys")
    cand = [k for k in base if k not in B0]
    e10 = sorted(sorted(cand, key=lambda k: h(f"{SEED}:exp25_e10:{k}"))[:N_E10])
    rows = {r: k for k in e10 for r in sorted([r for l in rows_lib[k].values() for r in l],
                                              key=lambda r: h(f"{SEED}:exp25_e10_rows:{r}"))[:16]}
    B10 = block(set(e10))
    pickle.dump({k: prox[k] for k in prox}, open(os.path.join(CACHE, "proximity.pkl"), "wb"))
    np05 = sorted(k for k in e10 if nps.get(k, -9) >= 0.5)
    json.dump({"E10": {"answers": e10, "query_rows": sorted(rows), "np05_answers": np05}}, open(os.path.join(HERE, "sets.json"), "w"))
    blk22 = json.load(open(f"{C22}/fp_block.json"))
    bkeys = set(blk22["keys"]) | B10
    json.dump({"keys": sorted(bkeys), "rows": blk22["rows"]}, open(os.path.join(CACHE, "fp_block.json"), "w"))
    out = {"pool_np0_coconut_fresh": len(base), "candidates_after_block": len(cand), "E10": {"molecules": len(e10), "queries": len(rows),
           "np05_molecules": len(np05)}, "E10_family_disjoint_from_previous": not (set(e10) & B0),
           "E10_not_previous": not (set(e10) & prev_all), "E10_all_in_coconut": all(map(in_coco, e10)),
           "fp_block": {"exp22_keys": len(blk22["keys"]), "E10_family_keys": len(B10), "keys": len(bkeys), "class1_rows": len(blk22["rows"])}}
    json.dump(out, open(os.path.join(CACHE, "sets_summary.json"), "w"), indent=2)
    log("sets " + json.dumps(out))


# ---- shared: scored sets --------------------------------------------------------------------------------------------
def scored_sets(log, compute):
    from casmi.pipeline2 import Config, score_candidates
    from casmi.splits import load_query_set
    from run import query_table  # exp05 helper

    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14"]).to_pydict()
    row_key = dict(zip(sm["row_id"], sm["scoring_ik14"]))
    del sm
    s25 = json.load(open(os.path.join(HERE, "sets.json")))
    s22 = json.load(open("experiments/exp22/sets.json"))
    prox = load_prox()
    relatives = lambda k, t: {kk for kk, v in prox[k][0] if v >= t}

    def scored(p, rows, mask_fn, sha, name):
        side = p + ".mask_sha256"
        if os.path.exists(p) and open(side).read().strip() != sha:
            raise RuntimeError(f"mask mismatch for {p}")
        if not os.path.exists(p):
            if not compute:
                raise RuntimeError(f"missing scored cache {p}; run --stage score")
            test = query_table(np.array(sorted(rows), dtype=np.int64), rows)
            sc = score_candidates(test, TRAIN, ASSETS, Config(), reference_row_mask=mask_fn, log=lambda s: print(f"    {name} {s}", flush=True))
            pickle.dump(sc, open(p + ".tmp", "wb"))
            os.replace(p + ".tmp", p)
            open(side, "w").write(sha)
        return pickle.load(open(p, "rb"))

    S, leak = {}, {}
    for sname, sets, cache in (("E10", s25, CACHE), ("E8", s22, C22)):
        qrows = {r: row_key[r] for r in sets[sname]["query_rows"]}
        for t, suf in ((0.5, "P050"), (0.7, "P070")):
            name = f"{sname}_{suf}"
            ex = set(sets[sname]["answers"])
            for k in sets[sname]["answers"]:
                ex |= relatives(k, t)
            exa = pa.array(sorted(ex), pa.string())
            sha = hashlib.sha256("\n".join(sorted(ex)).encode()).hexdigest()
            sc = scored(os.path.join(cache, f"scored_{name}.pkl"), qrows,
                        lambda row_id, ks, exa=exa: ~pc.is_in(ks, value_set=exa).to_numpy(zero_copy_only=False), sha, name)
            S[name] = (sc, qrows)
            leak[name] = {"excluded_keys": len(ex), "excluded_in_neighbours": sum(1 for d in sc.values() for kk, _ in d["nb_struct"] if kk in ex),
                          "excluded_in_training_candidates": sum(1 for d in sc.values() for c in d["train"] if c[0] in ex)}
            log(f"scored {name}: {len(sc)} molecules; leakage {json.dumps(leak[name])}")
    if not compute:
        E9rows = {r: row_key[r] for r in s22["E9"]["query_rows"]}
        S["E9"] = (pickle.load(open(f"{C22}/scored_E9.pkl", "rb")), E9rows)
        t16 = json.load(open("experiments/exp16/tuning_set.json"))
        s16b = json.load(open("experiments/exp16b/sets.json"))
        s18 = json.load(open("experiments/exp18/sets.json"))
        s20 = json.load(open("experiments/exp20/sets.json"))
        S["T_P050"] = (pickle.load(open("data/processed/exp16/scored_T_P050.pkl", "rb")), {r: row_key[r] for r in t16["query_rows"]})
        for n in ("E2_P050", "E2_P070"):
            S[n] = (pickle.load(open(f"data/processed/exp16b/scored_{n}.pkl", "rb")), {r: row_key[r] for r in s16b["E2"]["query_rows"]})
        for n in ("G1", "E1"):
            S[n] = (pickle.load(open(f"data/processed/exp16b/scored_{n}.pkl", "rb")), {r: row_key[r] for r in s16b[n]["query_rows"]})
        for n, sname in (("TR2a_P050", "TR2a"), ("TR2b_P070", "TR2b"), ("E3_P050", "E3"), ("E3_P070", "E3"), ("TR1", "TR1"), ("E4", "E4")):
            S[n] = (pickle.load(open(f"data/processed/exp18/scored_{n}.pkl", "rb")), {r: row_key[r] for r in s18[sname]["query_rows"]})
        for n, sname in (("E6_P050", "E6"), ("E6_P070", "E6"), ("E7", "E7")):
            S[n] = (pickle.load(open(f"data/processed/exp20/scored_{n}.pkl", "rb")), {r: row_key[r] for r in s20[sname]["query_rows"]})
        for g, p in (("np_class1", "data/processed/exp12/scored_np_class1.pkl"), ("e180_class1", "data/processed/exp12/scored_e180_class1.pkl")):
            q = load_query_set(g, "v5")
            S[g] = (pickle.load(open(p, "rb")), dict(zip(q.queries["row_id"].to_pylist(), q.queries["scoring_ik14"].to_pylist())))
    return S, leak, s25


# ---- stage: export (HPC training rows and variant configs) ----------------------------------------------------------
def stage_export(log):
    off = np.load(f"{C22}/store_off.npy")
    label = np.load(f"{C22}/store_label.npy")
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14"])
    assert np.array_equal(sm["row_id"].to_numpy(), np.arange(len(off) - 1))
    keys = sm["scoring_ik14"].to_pylist()
    blk = json.load(open(os.path.join(CACHE, "fp_block.json")))
    bkeys, brows = set(blk["keys"]), np.array(blk["rows"], np.int64)
    n = off[1:] - off[:-1]
    ok = (label >= 0) & (n > 0)
    ok[brows] = False
    ok &= np.array([k not in bkeys for k in keys])
    by_key = {}
    for r in np.flatnonzero(ok):
        by_key.setdefault(keys[r], []).append(int(r))
    tr, va = [], []
    for k, rs in by_key.items():
        rs = sorted(rs, key=lambda r: h(f"{SEED}:exp22_cap:{r}"))[:32]
        (va if h(f"{SEED}:exp22_val:{k}") % 50 == 0 else tr).extend(rs)
    tr, va = np.array(sorted(tr), np.int64), np.array(sorted(va), np.int64)
    d = os.path.join(CACHE, "hpc_rows")
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "train_rows.npy"), tr)
    np.save(os.path.join(d, "monitor_rows.npy"), va)
    os.makedirs("hpc/configs", exist_ok=True)
    for v in VARIANTS:
        c = {"name": f"exp25_{v}", "experiment": "exp25", "rows_dir": "exp25_rows", **CFG["fingerprint_models"]["variants"][v],
             "batch": 512, "weight_decay": 0.0, "seed": SEED}
        json.dump(c, open(f"hpc/configs/exp25_{v}.json", "w"), indent=2)
    info = {"eligible_spectra": int(ok.sum()), "molecules": len(by_key), "train_spectra": int(len(tr)), "monitor_spectra": int(len(va)),
            "blocked_keys": len(bkeys), "blocked_rows": int(len(brows)),
            "train_rows_sha256": hashlib.sha256(open(os.path.join(d, "train_rows.npy"), "rb").read()).hexdigest(),
            "monitor_rows_sha256": hashlib.sha256(open(os.path.join(d, "monitor_rows.npy"), "rb").read()).hexdigest()}
    json.dump(info, open(os.path.join(d, "rows_info.json"), "w"), indent=2)
    log("export " + json.dumps(info))


# ---- stage: main ----------------------------------------------------------------------------------------------------
def stage_main(log, workers):
    import rdkit
    from casmi.evaluation import peak_memory_mb
    from casmi.fpmodel import FEATURES_FP, FPModel, encode, fp_features
    from casmi.fragrank import FragmentAsset, query_spectra
    from casmi.learnrank import load_model, rerank_model
    from casmi.pipeline2 import MAX_GUESSES, _fp_matrix, _h, Config
    from casmi.rerank_features import PairwiseLogistic, candidate_features
    from run import query_table  # exp05 helper

    res = {"config_sha256": hashlib.sha256(open(os.path.join(HERE, "config.json"), "rb").read()).hexdigest()}
    S, leak, s25 = scored_sets(log, compute=False)
    res["leakage"] = leak
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    del st
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles"]).to_pydict()
    rep = dict(zip(mol["scoring_ik14"], mol["rep_smiles"]))
    del mol
    log("scored " + json.dumps({n: len(v[0]) for n, v in S.items()}))

    # ---- variants available (copied back from Rachel) -------------------------------------------------------------------
    avail = {}
    for v in VARIANTS:
        p = os.path.join(CACHE, v, "fp_model.npz")
        if os.path.exists(p):
            avail[v] = p
    res["variants_available"] = sorted(avail)
    res["variants_missing"] = [v for v in VARIANTS if v not in avail]
    if "V1_small" not in avail:
        res["decision"] = {"rule_met": False, "reason": "incomplete: V1_small not trained"}
        json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2)
        log("incomplete: V1_small missing")
        return

    St = {n: np.load(f"{C22}/store_{n}.npy", mmap_mode="r") for n in ("off", "mz", "w", "pmz", "pos", "acode")}
    off, smz, sw = np.asarray(St["off"]), St["mz"], St["w"]
    spmz, spos, sac = np.asarray(St["pmz"]), np.asarray(St["pos"]), np.asarray(St["acode"]).astype(np.int64)
    smap = pq.read_table(f"{ASSETS}/structure_map.parquet", columns=["normalized_smiles", "fp"])
    tfp = dict(zip(smap["normalized_smiles"].to_pylist(), _fp_matrix(smap["fp"])))
    del smap
    coc = pq.read_table(f"{ASSETS}/coconut.parquet", columns=["smiles", "fp"])
    cfp = dict(zip(coc["smiles"].to_pylist(), _fp_matrix(coc["fp"])))
    del coc
    missing = {"train": 0, "coconut": 0}

    def cand_fp(items):
        out = np.zeros((len(items), 256), np.uint8)
        for i, (_, _, kind, _, smi) in enumerate(items):
            vv = (tfp if kind == "train" else cfp).get(smi)
            if vv is None:
                missing[kind] += 1
            else:
                out[i] = vv
        return np.unpackbits(out, axis=1).astype(np.float64)

    # ---- base 11 features (fingerprint-independent; cached) -------------------------------------------------------------
    A = FragmentAsset("data/processed/fragments_v1")
    specs, BASE = {}, {}
    for n, (sc, rows) in S.items():
        p = os.path.join(CACHE, f"base_{n}.pkl")
        if os.path.exists(p):
            BASE[n] = pickle.load(open(p, "rb"))
            continue
        f22 = f"{C22}/features_{n}.pkl"
        f20 = f"data/processed/exp20/features_{n}.pkl"
        if os.path.exists(f22):
            b = pickle.load(open(f22, "rb"))
            base = {mid: (v[0], v[2]) for mid, v in b.items()}
        elif os.path.exists(f20):
            b = pickle.load(open(f20, "rb"))
            base = {mid: (v[0][:v[2]], v[3]) for mid, v in b.items()}
        else:
            rs = sorted(rows)
            qt = query_table(np.array(rs, dtype=np.int64), {r: rows[r] for r in rs})
            specs[n] = query_spectra(qt, Config())
            del qt
            base = {mid: candidate_features(d, specs[n].get(mid, []), A.masses, LAM) for mid, d in sc.items()}
        pickle.dump(base, open(p + ".tmp", "wb"))
        os.replace(p + ".tmp", p)
        BASE[n] = base
        log(f"base features {n}: {len(base)} queries")

    def positive(items, mid):
        for i, (_, _, kind, ident, _) in enumerate(items):
            if (kind == "train" and ident == mid) or (kind != "train" and ident in iks.get(mid, ())):
                return i
        return None

    def order_of(items, scores):
        return sorted(range(len(items)), key=lambda i: (-scores[i], items[i][1], _h(items[i][3], SEED)))

    def keyrank(items, mid, scores):
        p_ = positive(items, mid)
        return None if p_ is None else order_of(items, scores).index(p_) + 1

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
    cls = lambda n: "c1" if n in C1_SETS else "c2"

    def features_for(v):
        sha = hashlib.sha256(open(avail[v], "rb").read()).hexdigest()
        fpm = FPModel.load(avail[v])
        F = {}
        for n, (sc, rows) in S.items():
            p = os.path.join(CACHE, v, f"features_{n}.pkl")
            if os.path.exists(p) and open(p + ".tag").read().strip() == sha:
                F[n] = pickle.load(open(p, "rb"))
                continue
            byq = {}
            for r, k in rows.items():
                byq.setdefault(k, []).append(int(r))
            out = {}
            for mid in sc:
                rs = [r for r in sorted(byq.get(mid, [])) if off[r + 1] > off[r]]
                pr = fpm.predict(encode(off, smz, sw, spmz, spos, sac, np.array(rs, np.int64))).mean(axis=0) if rs else None
                items, X11 = BASE[n][mid]
                Xf = fp_features(pr, cand_fp(items)) if (pr is not None and len(items)) else np.zeros((len(items), 3))
                out[mid] = (items, np.column_stack([X11, Xf]) if len(items) else np.zeros((0, len(FEATURES_FP))), X11, pr is None)
            pickle.dump(out, open(p + ".tmp", "wb"))
            os.replace(p + ".tmp", p)
            open(p + ".tag", "w").write(sha)
            F[n] = out
        log(f"{v}: features done (model sha {sha[:12]})")
        return F, sha

    # ---- per variant: L2 by CV; across variants: best class-2 CV MRR --------------------------------------------------
    tq = [(n, mid) for n in TRAIN_SETS for mid in sorted(S[n][0])]
    fold = {q: h(f"{SEED}:exp25_fold:{q[1]}") % 5 for q in tq}
    cv_all, chosen = {}, None
    for v in VARIANTS:
        if v not in avail:
            continue
        F, sha = features_for(v)
        pos = {q: positive(F[q[0]][q[1]][0], q[1]) for q in tq}
        base_rr = {q: rr(keyrank(F[q[0]][q[1]][0], q[1], sc18(F[q[0]][q[1]][2]))) for q in tq}
        cv = {}
        for l2 in L2S:
            rr_m = {}
            for f in range(5):
                trn = [(F[n][m][1], pos[(n, m)]) for n, m in tq if fold[(n, m)] != f and pos[(n, m)] is not None and len(F[n][m][1]) > 1]
                model = PairwiseLogistic(l2, FEATURES_FP).fit(trn)
                for q in tq:
                    if fold[q] == f:
                        X = F[q[0]][q[1]][1]
                        rr_m[q] = rr(keyrank(F[q[0]][q[1]][0], q[1], model.score(X) if len(X) else np.zeros(0)))
            row = {}
            for c in ("c1", "c2"):
                qs = [q for q in tq if cls(q[0]) == c]
                row[f"cv_{c}_mrr"] = float(np.mean([rr_m[q] for q in qs]))
                row[f"sub006_{c}_mrr"] = float(np.mean([base_rr[q] for q in qs]))
            cv[str(l2)] = row
            log(f"{v} CV l2={l2}: {json.dumps({k: round(x, 4) for k, x in row.items()})}")
        qual = [l2 for l2 in L2S if cv[str(l2)]["cv_c1_mrr"] >= cv[str(l2)]["sub006_c1_mrr"] - 0.01
                and cv[str(l2)]["cv_c2_mrr"] >= cv[str(l2)]["sub006_c2_mrr"] - 0.01]
        sel = max(qual, key=lambda l2: (cv[str(l2)]["cv_c2_mrr"], l2)) if qual else None
        cv_all[v] = {"cv": cv, "qualifying_l2": qual, "selected_l2": sel, "fp_model_sha256": sha,
                     "selected_cv_c2": cv[str(sel)]["cv_c2_mrr"] if sel is not None else None}
        if sel is not None and (chosen is None or cv_all[v]["selected_cv_c2"] > cv_all[chosen]["selected_cv_c2"]):
            chosen = v  # strict >: ties stay with the smaller (earlier) variant
        del F
    res["training_queries"] = {"total": len(tq), "by_class": {c: sum(1 for q in tq if cls(q[0]) == c) for c in ("c1", "c2")}}
    json.dump(cv_all, open(os.path.join(HERE, "cv.json"), "w"), indent=2)
    res["cv"] = cv_all
    if chosen is None:
        res["decision"] = {"rule_met": False, "reason": "no variant has a qualifying L2 (null result)"}
        json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
        log("null: no qualifying variant")
        return
    sel = cv_all[chosen]["selected_l2"]
    res["chosen_variant"], res["selected_l2"] = chosen, sel
    F, sha = features_for(chosen)
    res["fp_model_sha256"] = sha
    pos = {q: positive(F[q[0]][q[1]][0], q[1]) for q in tq}
    model = PairwiseLogistic(sel, FEATURES_FP).fit([(F[n][m][1], pos[(n, m)]) for n, m in tq
                                                    if pos[(n, m)] is not None and len(F[n][m][1]) > 1])
    json.dump(model.to_dict(), open(os.path.join(HERE, "model.json"), "w"), indent=2)
    res["model"] = {"variant": chosen, "l2": sel, "weights": dict(zip(FEATURES_FP, [round(float(x), 4) for x in model.w]))}
    log(f"chosen {chosen}, l2={sel}; weights {json.dumps(res['model']['weights'])}")
    res["candidate_fingerprints_missing"] = missing
    res["queries_without_spectra"] = {n: sum(v[3] for v in F[n].values()) for n in F}

    # ---- evaluation (official-key matching) -------------------------------------------------------------------------
    np05 = set(s25["E10"]["np05_answers"])
    F["E10_np05"] = {m: v for m, v in F["E10_P050"].items() if m in np05}
    S["E10_np05"] = S["E10_P050"]
    M = {}
    res["sub006_equals_deployed_rerank_model"] = {}
    for n in EVAL:
        M[(n, "sub006")], M[(n, "model")] = {}, {}
        for mid, (items, X, X11, _) in F[n].items():
            M[(n, "sub006")][mid] = ranked_list(n, mid, items, sc18(X11))
            M[(n, "model")][mid] = ranked_list(n, mid, items, model.score(X) if len(X) else np.zeros(0))
        if n == "E10_np05":
            continue
        if n not in specs:
            rs = sorted(S[n][1])
            qt = query_table(np.array(rs, dtype=np.int64), {r: S[n][1][r] for r in rs})
            specs[n] = query_spectra(qt, Config())
            del qt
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
              "data/processed/exp10/official_keys.json", "data/processed/exp20/official_keys.json", "data/processed/exp23/official_keys.json", okp):
        if os.path.exists(p):
            okeys.update(json.load(open(p)))
    ans = {mid: rep.get(mid) for n in EVAL for mid in F[n]}
    with Pool(workers) as pool:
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
        se = float(d.std(ddof=1) / math.sqrt(len(d)))
        table[n] = {"n": len(mids), "sub006": float(a.mean()), "model": float(b.mean()), "gain": float(d.mean()), "se": se,
                    "z": float(d.mean() / se) if se > 0 else None, "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
                    "rank1_sub006": int(sum(rank(M[(n, "sub006")][m], m) == 1 for m in mids)),
                    "rank1_model": int(sum(rank(M[(n, "model")][m], m) == 1 for m in mids)),
                    "answer_in_pool": int(sum(positive(F[n][m][0], m) is not None for m in mids))}
        fr = []
        for m in mids:
            items, X, _, _ = F[n][m]
            p_ = positive(items, m)
            if p_ is not None:
                fr.append(1 + int((X[:, 11] > X[p_, 11]).sum()))
        table[n]["answer_fp_tani_rank_median"] = float(np.median(fr)) if fr else None
        for m in mids:
            rows_out.append([n, m, rank(M[(n, "sub006")][m], m) or "", rank(M[(n, "model")][m], m) or ""])
        log(f"{n}: {json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in table[n].items()})}")
    res["results"] = table
    t_ = table
    dec = {"E10_P050_gain": t_["E10_P050"]["gain"], "E10_P050_se": t_["E10_P050"]["se"], "E10_P050_z": t_["E10_P050"]["z"],
           "c1_E10_P050_gain_gt_2se": t_["E10_P050"]["gain"] > 2 * t_["E10_P050"]["se"],
           "loss_E10_P070": -t_["E10_P070"]["gain"], "losses_class1": {n: -t_[n]["gain"] for n in ("E9", "np_class1", "e180_class1")}}
    dec["c2_E10_P070_loss_le_0.01"] = dec["loss_E10_P070"] <= 0.01
    dec["c3_class1_losses_le_0.01"] = all(x <= 0.01 for x in dec["losses_class1"].values())
    dec["rule_met"] = bool(dec["c1_E10_P050_gain_gt_2se"] and dec["c2_E10_P070_loss_le_0.01"] and dec["c3_class1_losses_le_0.01"])
    res["decision"] = dec
    res["mixture_descriptive"] = 0.16 * t_["np_class1"]["gain"] + 0.25 * t_["E10_P050"]["gain"]
    log(f"decision {json.dumps(dec)}; mixture (descriptive) {res['mixture_descriptive']:.4f}")
    with open(os.path.join(HERE, "per_molecule.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "scoring_ik14", "rank_sub006", "rank_model"])
        w.writerows(rows_out)
    res["peak_memory_mb"] = round(peak_memory_mb(), 1)
    res["versions"] = {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__, "numpy": np.__version__}
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
    log("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sets", "score", "export", "main"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.chdir(os.path.join(HERE, "..", ".."))
    from casmi.evaluation import peak_memory_mb
    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    log(f"config sha256 {hashlib.sha256(open(os.path.join(HERE, 'config.json'), 'rb').read()).hexdigest()}")
    if args.stage == "sets":
        stage_sets(log)
    elif args.stage == "score":
        scored_sets(log, compute=True)
    elif args.stage == "export":
        stage_export(log)
    else:
        stage_main(log, args.workers)


if __name__ == "__main__":
    main()
