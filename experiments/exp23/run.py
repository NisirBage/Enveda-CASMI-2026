"""exp23 (exp22 code with exp23 paths; see experiments/exp23/config.json). exp22: spectrum -> fingerprint model as reranker features, against sub006. See config.json (pre-registered).

Run from the project root, in order:
  .venv/Scripts/python experiments/exp22/run.py --stage sets     -> experiments/exp22/sets.json, data/processed/exp22/fp_block.json
  .venv/Scripts/python experiments/exp22/run.py --stage store    -> data/processed/exp22/store_*.npy (cleaned training spectra + labels)
  .venv/Scripts/python experiments/exp22/train_fp.py             -> data/processed/exp22/fp_model.npz, experiments/exp22/fp_training.json
  .venv/Scripts/python experiments/exp22/run.py --stage main     -> cv.json, model.json, results.json, per_molecule.csv
Caches (git-ignored) in data/processed/exp22/. Stages are cached, so an interrupted run resumes.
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
CACHE = "data/processed/exp23"
C22 = "data/processed/exp22"  # exp22 store, proximity, scored caches and features (reused read-only)
Z_BAR = 2.5
TRAIN, ASSETS = "data/raw/train.parquet", "data/processed/submission_bundle_v2"
LAM = 1.5
L2S = [1.0, 10.0, 100.0, 1000.0]
TEST_ADDUCTS = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"}
C1_SETS = {"TR1", "G1", "E1", "E4", "E7", "E9", "np_class1", "e180_class1"}
TRAIN_SETS = ["TR2a_P050", "TR2b_P070", "T_P050", "E2_P050", "E2_P070", "E3_P050", "E3_P070", "E6_P050", "E6_P070",
              "TR1", "G1", "E1", "E4", "E7"]
EVAL = ["E8_P050", "E8_P070", "E9", "np_class1", "e180_class1"]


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


# ---- stage: sets ----------------------------------------------------------------------------------------------------
def stage_sets(log):
    from casmi.pipeline2 import _POP, _fp_matrix
    from casmi.splits import load_query_set
    folds = pq.read_table("data/processed/splits_v5/molecule_folds.parquet", columns=["scoring_ik14", "np_score", "mass"]).to_pydict()
    nps, mass = dict(zip(folds["scoring_ik14"], folds["np_score"])), dict(zip(folds["scoring_ik14"], folds["mass"]))
    used = set(pq.read_table("data/processed/splits_v5/query_molecules.parquet", columns=["scoring_ik14"])["scoring_ik14"].to_pylist())
    e15 = json.load(open("experiments/exp15/populations.json"))
    used |= set(e15["A_np"]["answers"]) | set(e15["B_e180"]["answers"])
    t16 = json.load(open("experiments/exp16/tuning_set.json"))
    s16b = json.load(open("experiments/exp16b/sets.json"))
    s18 = json.load(open("experiments/exp18/sets.json"))
    s20 = json.load(open("experiments/exp20/sets.json"))
    prev = {"T": t16["answers"], **{n: s16b[n]["answers"] for n in ("G1", "E1", "E2")},
            **{n: s18[n]["answers"] for n in ("E3", "E4", "TR2a", "TR2b", "TR1")}, **{n: s20[n]["answers"] for n in s20}}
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
    base = sorted(k for k in rows_lib if k not in used and k not in prev_all and nps.get(k, -9) >= 1.0 and 157 <= mass.get(k, 0) <= 1159)
    in_coco = lambda k: bool(iks.get(k, set()) & coco)

    smap = pq.read_table(f"{ASSETS}/structure_map.parquet", columns=["scoring_ik14", "fp"])
    s_key = smap["scoring_ik14"].to_pylist()
    fp = _fp_matrix(smap["fp"])
    nbits = _POP[fp].sum(axis=1).astype(np.float64)
    keys_u, code = np.unique(np.array(s_key, dtype=object), return_inverse=True)
    rows_of = {}
    for i, k in enumerate(s_key):
        rows_of.setdefault(k, []).append(i)
    ppath = os.path.join(CACHE, "proximity.pkl")
    prox = {}
    for p in ("data/processed/exp16b/proximity.pkl", "data/processed/exp18/proximity.pkl", "data/processed/exp20/proximity.pkl", ppath):
        if os.path.exists(p):
            prox.update(pickle.load(open(p, "rb")))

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
    e8 = sorted(k for k in base if in_coco(k) and k not in B0)
    E8 = {"answers": e8, "rows": {r: k for k in e8 for r in sorted([r for l in rows_lib[k].values() for r in l],
                                                                    key=lambda r: h(f"{SEED}:exp22_e8_rows:{r}"))[:16]}}
    B8 = block(set(e8))
    c9 = [k for k in base if len(rows_lib[k]) >= 2 and k not in B8]
    sel9 = sorted(sorted(c9, key=lambda k: h(f"{SEED}:exp22_e9:{k}"))[:300])
    rows9 = {}
    for k in sel9:
        lib = sorted(rows_lib[k], key=lambda l: h(f"{SEED}:exp16b_lib:{k}:{l}"))[0]
        for r in sorted(rows_lib[k][lib], key=lambda r: h(f"{SEED}:exp16b_rows:{r}"))[:16]:
            rows9[r] = k
    E9 = {"answers": sel9, "rows": rows9}
    json.dump({n: {"answers": S["answers"], "query_rows": sorted(S["rows"])} for n, S in (("E8", E8), ("E9", E9))},
              open(os.path.join(HERE, "sets.json"), "w"))

    # fingerprint-model leakage block
    c2_answers = set(t16["answers"]) | set(s16b["E2"]["answers"]) | {k for n in ("E3", "TR2a", "TR2b") for k in s18[n]["answers"]} \
        | set(s20["E6"]["answers"]) | set(e8)
    block_keys = block(c2_answers)
    c1_rows = set(s16b["G1"]["query_rows"]) | set(s16b["E1"]["query_rows"]) | set(s18["TR1"]["query_rows"]) | set(s18["E4"]["query_rows"]) \
        | set(s20["E7"]["query_rows"]) | set(rows9)
    for g in ("np_class1", "e180_class1"):
        c1_rows |= set(load_query_set(g, "v5").queries["row_id"].to_pylist())
    pickle.dump(prox, open(ppath, "wb"))
    json.dump({"keys": sorted(block_keys), "rows": sorted(int(r) for r in c1_rows)}, open(os.path.join(CACHE, "fp_block.json"), "w"))
    out = {"pool_base": len(base), "E8": {"molecules": len(e8), "queries": len(E8["rows"])}, "E9": {"molecules": len(sel9), "queries": len(rows9),
           "candidates": len(c9)}, "E8_family_disjoint_from_previous": not (set(e8) & B0), "E9_vs_E8_families": not (set(sel9) & B8),
           "E9_not_previous": not (set(sel9) & prev_all), "fp_block": {"class2_answers": len(c2_answers), "blocked_keys": len(block_keys),
                                                                       "class1_query_rows": len(c1_rows)}}
    json.dump(out, open(os.path.join(CACHE, "sets_summary.json"), "w"), indent=2)
    log("sets " + json.dumps(out))


# ---- stage: store ---------------------------------------------------------------------------------------------------
def _clean_group(rg):
    from casmi.fpmodel import adduct_code
    from casmi.pipeline2 import Config
    from casmi.spectra import clean_spectrum
    cfg = Config()
    t = pq.ParquetFile(TRAIN).read_row_group(rg, columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "ionization_mode",
                                                          "adduct", "normalized_smiles"])
    # flat Arrow buffers instead of Python lists (memory); clean_spectrum converts to float64 either way, so results are identical
    A, B = t["ms2_mzs"].combine_chunks(), t["ms2_normalized_intensities"].combine_chunks()
    ao, av = A.offsets.to_numpy(), A.values.to_numpy(zero_copy_only=False)
    bo, bv = B.offsets.to_numpy(), B.values.to_numpy(zero_copy_only=False)
    an, bn = A.is_null().to_numpy(zero_copy_only=False), B.is_null().to_numpy(zero_copy_only=False)
    pmz = t["precursor_mz"].to_numpy(zero_copy_only=False)
    out_mz, out_w, n = [], [], []
    for i, p in enumerate(pmz):
        a = av[ao[i]:ao[i + 1]] if not an[i] else av[:0]
        b = bv[bo[i]:bo[i + 1]] if not bn[i] else bv[:0]
        m, it = clean_spectrum(a, b, p, min_rel_intensity=cfg.min_rel_intensity, max_peaks=cfg.max_peaks,
                               precursor_margin=cfg.precursor_margin)
        out_mz.append(m)
        out_w.append(np.sqrt(it))
        n.append(len(m))
    return (np.concatenate(out_mz).astype(np.float32), np.concatenate(out_w).astype(np.float32), np.array(n, np.int64),
            pmz.astype(np.float64), np.array([1.0 if x == "positive" else 0.0 for x in t["ionization_mode"].to_pylist()], np.float32),
            np.array([adduct_code(x) for x in t["adduct"].to_pylist()], np.int8), t["normalized_smiles"].to_pylist())


def stage_store(log, workers):
    done = os.path.join(CACHE, "store_done.json")
    if os.path.exists(done):
        log("store exists")
        return
    smap = pq.read_table(f"{ASSETS}/structure_map.parquet", columns=["normalized_smiles", "fp"])
    sidx = {s: i for i, s in enumerate(smap["normalized_smiles"].to_pylist())}
    from casmi.pipeline2 import _fp_matrix
    np.save(os.path.join(CACHE, "store_fp.npy"), np.ascontiguousarray(_fp_matrix(smap["fp"])))
    del smap
    ng = pq.ParquetFile(TRAIN).num_row_groups
    parts = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap(_clean_group, range(ng))):
            parts.append(r[:6] + (np.array([sidx.get(s, -1) for s in r[6]], np.int32),))
            log(f"store row group {i + 1}/{ng}")
    n = np.concatenate([p[2] for p in parts])
    np.save(os.path.join(CACHE, "store_off.npy"), np.concatenate([[0], np.cumsum(n)]).astype(np.int64))
    for j, name in ((0, "mz"), (1, "w"), (3, "pmz"), (4, "pos"), (5, "acode"), (6, "label")):
        np.save(os.path.join(CACHE, f"store_{name}.npy"), np.concatenate([p[j] for p in parts]))
    summ = {"spectra": int(len(n)), "peaks": int(n.sum()), "empty": int((n == 0).sum()), "unlabelled": int(sum((p[6] < 0).sum() for p in parts))}
    json.dump(summ, open(done, "w"), indent=2)
    log("store " + json.dumps(summ))


def stage_main(log, workers, score_only=False):
    import rdkit
    from casmi.evaluation import peak_memory_mb
    from casmi.fpmodel import FEATURES_FP, FPModel, encode, fp_features
    from casmi.fragrank import FragmentAsset, query_spectra
    from casmi.learnrank import load_model, rerank_model
    from casmi.pipeline2 import MAX_GUESSES, _fp_matrix, _h, Config, score_candidates
    from casmi.rerank_features import PairwiseLogistic, candidate_features
    from casmi.splits import load_query_set
    from run import query_table  # exp05 helper

    res = {"config_sha256": hashlib.sha256(open(os.path.join(HERE, "config.json"), "rb").read()).hexdigest()}
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14"]).to_pydict()
    row_key = dict(zip(sm["row_id"], sm["scoring_ik14"]))
    del sm
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    del st
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles"]).to_pydict()
    rep = dict(zip(mol["scoring_ik14"], mol["rep_smiles"]))
    del mol
    t16 = json.load(open("experiments/exp16/tuning_set.json"))
    s16b = json.load(open("experiments/exp16b/sets.json"))
    s18 = json.load(open("experiments/exp18/sets.json"))
    s20 = json.load(open("experiments/exp20/sets.json"))
    s22 = json.load(open(os.path.join(HERE, "..", "exp22", "sets.json")))
    prox = pickle.load(open(os.path.join(C22, "proximity.pkl"), "rb"))
    relatives = lambda k, t: {kk for kk, v in prox[k][0] if v >= t}

    # ---- masked scoring (new sets) and cached scoring (reused sets) ----------------------------------------------------
    def scored(name, rows, mask_fn, sha):
        p = os.path.join(C22, f"scored_{name}.pkl")
        side = p + ".mask_sha256"
        if os.path.exists(p) and (not os.path.exists(side) or open(side).read().strip() != sha):
            os.replace(p, p + ".superseded")
        if not os.path.exists(p):
            raise RuntimeError(f"exp23 reuses exp22 scoring; missing or mask mismatch: {p}")
            test = query_table(np.array(sorted(rows), dtype=np.int64), rows)
            sc = score_candidates(test, TRAIN, ASSETS, Config(), reference_row_mask=mask_fn, log=lambda s: print(f"    {name} {s}", flush=True))
            pickle.dump(sc, open(p + ".tmp", "wb"))
            os.replace(p + ".tmp", p)
            open(side, "w").write(sha)
        return pickle.load(open(p, "rb"))

    S, leak = {}, {}
    E8rows = {r: row_key[r] for r in s22["E8"]["query_rows"]}
    for name, t in (("E8_P050", 0.5), ("E8_P070", 0.7)):
        ex = set(s22["E8"]["answers"])
        for k in s22["E8"]["answers"]:
            ex |= relatives(k, t)
        exa = pa.array(sorted(ex), pa.string())
        sha = hashlib.sha256("\n".join(sorted(ex)).encode()).hexdigest()
        sc = scored(name, E8rows, lambda row_id, ks, exa=exa: ~pc.is_in(ks, value_set=exa).to_numpy(zero_copy_only=False), sha)
        S[name] = (sc, E8rows)
        leak[name] = {"excluded_keys": len(ex), "excluded_in_neighbours": sum(1 for d in sc.values() for kk, _ in d["nb_struct"] if kk in ex),
                      "excluded_in_training_candidates": sum(1 for d in sc.values() for c in d["train"] if c[0] in ex)}
        log(f"scored {name}: {len(sc)} molecules; leakage {json.dumps(leak[name])}")
    E9rows = {r: row_key[r] for r in s22["E9"]["query_rows"]}
    exr = pa.array(sorted(E9rows), pa.int64())
    sha = hashlib.sha256(("rows:" + ",".join(map(str, sorted(E9rows)))).encode()).hexdigest()
    S["E9"] = (scored("E9", E9rows, lambda row_id, ks, exr=exr: ~pc.is_in(pa.array(row_id), value_set=exr).to_numpy(zero_copy_only=False), sha),
               E9rows)
    res["leakage"] = leak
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
    log("scored " + json.dumps({n: len(v[0]) for n, v in S.items()}))
    if score_only:
        return
    fpm_path = os.path.join(CACHE, "fp_model.npz")
    res["fp_model_sha256"] = hashlib.sha256(open(fpm_path, "rb").read()).hexdigest()
    fpm = FPModel.load(fpm_path)

    # ---- fingerprint predictions per query (mean over its rows; same cleaned spectra as the store) ----------------------
    St = {n: np.load(os.path.join(C22, f"store_{n}.npy"), mmap_mode="r") for n in ("off", "mz", "w", "pmz", "pos", "acode")}
    off, smz, sw = np.asarray(St["off"]), St["mz"], St["w"]
    spmz, spos, sac = np.asarray(St["pmz"]), np.asarray(St["pos"]), np.asarray(St["acode"]).astype(np.int64)
    PRED = {}
    ppath = os.path.join(CACHE, "fp_pred.pkl")
    if os.path.exists(ppath) and open(ppath + ".tag").read().strip() == res["fp_model_sha256"]:
        PRED = pickle.load(open(ppath, "rb"))
    for n, (sc, rows) in S.items():
        if n in PRED:
            continue
        byq = {}
        for r, k in rows.items():
            byq.setdefault(k, []).append(int(r))
        PRED[n] = {}
        for mid in sc:
            rs = sorted(byq.get(mid, []))
            rs = [r for r in rs if off[r + 1] > off[r]]
            PRED[n][mid] = fpm.predict(encode(off, smz, sw, spmz, spos, sac, np.array(rs, np.int64))).mean(axis=0) if rs else None
    pickle.dump(PRED, open(ppath, "wb"))
    open(ppath + ".tag", "w").write(res["fp_model_sha256"])
    log("fingerprint predictions done")

    # ---- candidate fingerprints -----------------------------------------------------------------------------------------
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
            v = (tfp if kind == "train" else cfp).get(smi)
            if v is None:
                missing[kind] += 1
            else:
                out[i] = v
        return np.unpackbits(out, axis=1).astype(np.float64)

    # ---- features ---------------------------------------------------------------------------------------------------
    A = FragmentAsset("data/processed/fragments_v1")
    specs, F = {}, {}
    for n, (sc, rows) in S.items():
        p = os.path.join(CACHE, f"features_{n}.pkl")
        if os.path.exists(p) and open(p + ".tag").read().strip() == res["fp_model_sha256"]:
            F[n] = pickle.load(open(p, "rb"))
        else:
            f20 = f"data/processed/exp20/features_{n}.pkl"
            base = None
            if os.path.exists(f20):
                b20 = pickle.load(open(f20, "rb"))
                base = {mid: (v[0][:v[2]], v[3]) for mid, v in b20.items()}
                del b20
            elif os.path.exists(os.path.join(C22, f"features_{n}.pkl")):  # exp22's 11 base features (fingerprint-independent)
                b22 = pickle.load(open(os.path.join(C22, f"features_{n}.pkl"), "rb"))
                base = {mid: (v[0], v[2]) for mid, v in b22.items()}
                del b22
            elif n in ("E8_P050", "E8_P070", "E9"):
                rs = sorted(rows)
                qt = query_table(np.array(rs, dtype=np.int64), {r: rows[r] for r in rs})
                specs[n] = query_spectra(qt, Config())
                del qt
                base = {mid: candidate_features(d, specs[n].get(mid, []), A.masses, LAM) for mid, d in sc.items()}
            out = {}
            for mid in sc:
                items, X11 = base[mid]
                pr = PRED[n][mid]
                Xf = fp_features(pr, cand_fp(items)) if pr is not None else np.zeros((len(items), 3))
                out[mid] = (items, np.column_stack([X11, Xf]) if len(items) else np.zeros((0, len(FEATURES_FP))), X11)
            pickle.dump(out, open(p + ".tmp", "wb"))
            os.replace(p + ".tmp", p)
            open(p + ".tag", "w").write(res["fp_model_sha256"])
            F[n] = out
        log(f"features {n}: {len(F[n])} queries, mean candidates {np.mean([len(v[0]) for v in F[n].values()]):.1f}")
    res["candidate_fingerprints_missing"] = missing
    res["queries_without_spectra"] = {n: sum(v is None for v in PRED[n].values()) for n in PRED}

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
    cls = lambda n: "c1" if n in C1_SETS else "c2"

    # ---- cross-validated selection --------------------------------------------------------------------------------------
    tq = [(n, mid) for n in TRAIN_SETS for mid in sorted(F[n])]
    fold = {q: h(f"{SEED}:exp22_fold:{q[1]}") % 5 for q in tq}
    pos = {q: positive(F[q[0]][q[1]][0], q[1]) for q in tq}
    res["training_queries"] = {"total": len(tq), "with_positive": sum(v is not None for v in pos.values()),
                               "by_class": {c: sum(1 for q in tq if cls(q[0]) == c) for c in ("c1", "c2")}}
    log("training queries " + json.dumps(res["training_queries"]))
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
        log(f"CV l2={l2}: {json.dumps({k: round(v, 4) for k, v in row.items()})}")
    json.dump(cv, open(os.path.join(HERE, "cv.json"), "w"), indent=2)
    res["cv"] = cv
    qual = [l2 for l2 in L2S if cv[str(l2)]["cv_c1_mrr"] >= cv[str(l2)]["sub006_c1_mrr"] - 0.01
            and cv[str(l2)]["cv_c2_mrr"] >= cv[str(l2)]["sub006_c2_mrr"] - 0.01]
    res["qualifying_l2"] = qual
    if not qual:
        res["decision"] = {"rule_met": False, "reason": "no L2 strength passes the class-1 / class-2 CV guards (null result)"}
        json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
        log("null: no qualifying L2")
        return
    sel = max(qual, key=lambda l2: (cv[str(l2)]["cv_c2_mrr"], l2))
    res["selected_l2"] = sel
    model = PairwiseLogistic(sel, FEATURES_FP).fit([(F[n][m][1], pos[(n, m)]) for n, m in tq
                                                    if pos[(n, m)] is not None and len(F[n][m][1]) > 1])
    json.dump(model.to_dict(), open(os.path.join(HERE, "model.json"), "w"), indent=2)
    res["model"] = {"l2": sel, "weights": dict(zip(FEATURES_FP, [round(float(x), 4) for x in model.w]))}
    log(f"selected l2={sel}; weights {json.dumps(res['model']['weights'])}")

    # ---- evaluation (official-key matching) -------------------------------------------------------------------------
    M = {}
    res["sub006_equals_deployed_rerank_model"] = {}
    for n in EVAL:
        M[(n, "sub006")], M[(n, "model")] = {}, {}
        for mid, (items, X, X11) in F[n].items():
            M[(n, "sub006")][mid] = ranked_list(n, mid, items, sc18(X11))
            M[(n, "model")][mid] = ranked_list(n, mid, items, model.score(X) if len(X) else np.zeros(0))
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
              "data/processed/exp10/official_keys.json", "data/processed/exp20/official_keys.json", okp):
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
        table[n] = {"sub006": round(float(a.mean()), 4), "model": round(float(b.mean()), 4), "gain": round(float(d.mean()), 4),
                    "se": round(float(d.std(ddof=1) / math.sqrt(len(d))), 4),
                    "gain_exact": float(d.mean()), "se_exact": float(d.std(ddof=1) / math.sqrt(len(d))), "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
                    "rank1_sub006": int(sum(rank(M[(n, "sub006")][m], m) == 1 for m in mids)),
                    "rank1_model": int(sum(rank(M[(n, "model")][m], m) == 1 for m in mids)),
                    "answer_in_pool": int(sum(positive(F[n][m][0], m) is not None for m in mids))}
        fr = []
        for m in mids:
            items, X, _ = F[n][m]
            p_ = positive(items, m)
            if p_ is not None:
                fr.append(1 + int((X[:, 11] > X[p_, 11]).sum()))
        table[n]["answer_fp_tani_rank_median"] = float(np.median(fr)) if fr else None
        for m in mids:
            rows_out.append([n, m, rank(M[(n, "sub006")][m], m) or "", rank(M[(n, "model")][m], m) or ""])
        log(f"{n}: {json.dumps(table[n])}")
    res["results"] = table
    t_ = table
    dec = {"E8_P050_gain": t_["E8_P050"]["gain"], "E8_P050_se": t_["E8_P050"]["se"],
           "E8_P050_z_exact": t_["E8_P050"]["gain_exact"] / t_["E8_P050"]["se_exact"],
           "c1_E8_P050_gain_gt_2.5se": t_["E8_P050"]["gain_exact"] > Z_BAR * t_["E8_P050"]["se_exact"],
           "loss_E8_P070": -t_["E8_P070"]["gain"], "losses_class1": {n: -t_[n]["gain"] for n in ("E9", "np_class1", "e180_class1")}}
    dec["c2_E8_P070_loss_le_0.01"] = dec["loss_E8_P070"] <= 0.01
    dec["c3_class1_losses_le_0.01"] = all(v <= 0.01 for v in dec["losses_class1"].values())
    dec["rule_met"] = bool(dec["c1_E8_P050_gain_gt_2.5se"] and dec["c2_E8_P070_loss_le_0.01"] and dec["c3_class1_losses_le_0.01"])
    res["decision"] = dec
    res["mixture_descriptive"] = round(0.16 * t_["np_class1"]["gain"] + 0.25 * t_["E8_P050"]["gain"], 4)
    log(f"decision {json.dumps(dec)}; mixture (descriptive) {res['mixture_descriptive']}")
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
    ap.add_argument("--stage", choices=["main"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.chdir(os.path.join(HERE, "..", ".."))
    from casmi.evaluation import peak_memory_mb
    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    log(f"config sha256 {hashlib.sha256(open(os.path.join(HERE, 'config.json'), 'rb').read()).hexdigest()}")
    if False:
        stage_sets(log)
    elif args.stage == "store":
        stage_store(log, args.workers)
    else:
        stage_main(log, args.workers, score_only=args.stage == "score")


if __name__ == "__main__":
    main()
