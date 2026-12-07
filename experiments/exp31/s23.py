"""exp31 S2 + S3: E11 strata and the reachability gate (no ranking). See config.json (stages S2, S3).

  .venv/Scripts/python experiments/exp31/s23.py --stage embed   -> data/processed/exp31/pool_*.npy (C1b molecule embeddings of the seed pool)
  .venv/Scripts/python experiments/exp31/s23.py --stage sets    -> data/processed/exp31/e11_strata.pkl, experiments/exp31/strata.json
  .venv/Scripts/python experiments/exp31/s23.py --stage reach   -> experiments/exp31/reach.json, reach_per_molecule.csv

Seed pool = training structures (structure_map, one row per fast key) + COCONUT structures whose fast key is not a training one.
Per E11 molecule (query = its E11 query rows with a non-empty spectrum):
  query embedding: C1b renormalised mean (as exp29); neutral mass: median over its rows of pipeline2._neutral(precursor, adduct, mode).
  stratum removals: Q100 = the answer (structure_map rows with its scoring key, COCONUT rows with one of its InChIKey14s);
                    Q070 / Q050 = also every pool structure with Tanimoto >= 0.7 / 0.5 to the answer (max over the answer's fps).
  seeds: top 50 remaining pool structures by cosine, |exact mass - neutral mass| <= 250 Da.
  products: casmi.generate.edit_products of each seed, within 10 ppm of the neutral mass, fast key not one of the remaining pool keys
            within 10 ppm (already a candidate) and not a seed; deduplicated; top 100 by C1b cosine of the product.
  reachable: the answer's official key (casmi.identity.canonicalize_smiles_to_ik14) among the kept products.
Gate (pre-registered): reachable share on E11_Q070 >= 8%.
"""
from __future__ import annotations

import argparse, csv, hashlib, importlib.util, json, math, os, pickle, sys, time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
os.chdir(ROOT); sys.path.insert(0, "src")

OUT = "data/processed/exp31"
CE = f"{OUT}/C1b/ce_model.npz"
ASSETS = "data/processed/submission_bundle_v2"
C22 = "data/processed/exp22"
K_SEEDS, SEED_DA, PPM, CAP, GATE = 50, 250.0, 10.0, 100, 0.08
STRATA = {"E11_Q100": None, "E11_Q070": 0.7, "E11_Q050": 0.5}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def load_ce():
    from casmi.cembed import CEModel
    tj = json.load(open(f"{OUT}/C1b/training.json"))
    if sha(CE) != tj["ce_model_sha256"] or tj["numpy_torch_max_abs_diff"] >= 1e-4:
        raise SystemExit("C1b ce_model.npz does not match training.json or failed the numpy check")
    return CEModel.load(CE), tj


def pool():
    from casmi.pipeline2 import _fp_matrix
    sm = pq.read_table(f"{ASSETS}/structure_map.parquet", columns=["normalized_smiles", "scoring_ik14", "inchikey14", "exact_mass", "fp"])
    co = pq.read_table(f"{ASSETS}/coconut.parquet", columns=["smiles", "fast_ik14", "exact_mass", "fp"])
    s_fast = sm["inchikey14"].to_pylist()
    first = {}
    for i, k in enumerate(s_fast):
        first.setdefault(k, i)
    si = np.array(sorted(first.values()), np.int64)
    tr_fast = set(s_fast)
    c_fast = co["fast_ik14"].to_pylist()
    ci = np.array([i for i, k in enumerate(c_fast) if k not in tr_fast], np.int64)
    P = {"smiles": [sm["normalized_smiles"][int(i)].as_py() for i in si] + [co["smiles"][int(i)].as_py() for i in ci],
         "fast": [s_fast[i] for i in si] + [c_fast[i] for i in ci],
         "skey": [sm["scoring_ik14"][int(i)].as_py() for i in si] + [None] * len(ci),
         "mass": np.concatenate([sm["exact_mass"].to_numpy()[si], co["exact_mass"].to_numpy()[ci]]).astype(np.float64),
         "fp": np.concatenate([_fp_matrix(sm["fp"])[si], _fp_matrix(co["fp"])[ci]]),
         "n_train": len(si), "n_coconut": len(ci)}
    return P


def stage_embed(log):
    cem, tj = load_ce()
    P = pool()
    E = np.zeros((len(P["fast"]), cem.p["M_W" + str(sum(1 for k in cem.p if k.startswith("M_W")))].shape[1]), np.float16)
    for a in range(0, len(E), 20000):
        bits = np.unpackbits(P["fp"][a:a + 20000], axis=1).astype(np.float32)
        E[a:a + 20000] = cem.embed_molecules(bits).astype(np.float16)
    np.save(f"{OUT}/pool_emb.npy", E)
    json.dump({"ce_model_sha256": tj["ce_model_sha256"], "n": len(E), "n_train": P["n_train"], "n_coconut": P["n_coconut"]},
              open(f"{OUT}/pool_emb.json", "w"), indent=2)
    log(f"pool embeddings {E.shape} (training {P['n_train']}, COCONUT {P['n_coconut']})")


def queries():
    from casmi.pipeline2 import _neutral
    S = json.load(open(os.path.join(HERE, "sets.json")))["E11"]
    meta = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14", "precursor_mz", "adduct", "ionization_mode"]).to_pydict()
    off = np.load(f"{C22}/store_off.npy")
    q = {}
    for r in S["query_rows"]:
        if off[r + 1] > off[r]:
            q.setdefault(meta["scoring_ik14"][r], []).append(r)
    nm = {k: float(np.nanmedian([_neutral(meta["precursor_mz"][r], meta["adduct"][r], meta["ionization_mode"][r]) for r in rs])) for k, rs in q.items()}
    return S["answers"], q, nm


def stage_sets(log):
    from casmi.pipeline2 import _POP
    answers, q, nm = queries()
    P = pool()
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    smf = pq.read_table(f"{ASSETS}/structure_map.parquet", columns=["scoring_ik14", "fp"])
    from casmi.pipeline2 import _fp_matrix
    sfp = _fp_matrix(smf["fp"]); skeys = smf["scoring_ik14"].to_pylist()
    rows_of = {}
    for i, k in enumerate(skeys):
        rows_of.setdefault(k, []).append(i)
    fp = P["fp"]; nb = _POP[fp].sum(axis=1).astype(np.float64)
    fast_idx = {}
    for i, k in enumerate(P["fast"]):
        fast_idx.setdefault(k, []).append(i)
    R, summ = {}, {}
    for n, k in enumerate(answers):
        ident = {i for f in iks.get(k, ()) for i in fast_idx.get(f, [])} | {i for i, s in enumerate(P["skey"][:P["n_train"]]) if s == k}
        best = np.zeros(len(nb))
        for j in rows_of.get(k, []):
            a = sfp[j]; inter = _POP[np.bitwise_and(fp, a)].sum(axis=1).astype(np.float64)
            best = np.maximum(best, inter / np.maximum(nb + float(_POP[a].sum()) - inter, 1))
        R[k] = {"Q100": np.array(sorted(ident), np.int64), "Q070": np.array(sorted(ident | set(np.flatnonzero(best >= 0.7).tolist())), np.int64),
                "Q050": np.array(sorted(ident | set(np.flatnonzero(best >= 0.5).tolist())), np.int64),
                "nearest_remaining_Q100": float(np.max(np.delete(best, list(ident)))) if len(ident) < len(best) else 0.0,
                "has_fp": bool(rows_of.get(k))}
        if n % 50 == 49:
            log(f"  strata {n + 1}/{len(answers)}")
    pickle.dump(R, open(f"{OUT}/e11_strata.pkl", "wb"))
    nr = np.array([R[k]["nearest_remaining_Q100"] for k in answers])
    summ = {"molecules": len(answers), "with_query_spectra": sum(k in q for k in answers), "answer_fp_found": sum(R[k]["has_fp"] for k in answers),
            "removed_mean": {s: float(np.mean([len(R[k][s]) for k in answers])) for s in ("Q100", "Q070", "Q050")},
            "nearest_remaining_relative_Q100_quartiles": np.quantile(nr, [0.25, 0.5, 0.75]).round(3).tolist(),
            "share_with_relative_ge_0.7": float(np.mean(nr >= 0.7)), "share_with_relative_ge_0.5": float(np.mean(nr >= 0.5))}
    json.dump(summ, open(os.path.join(HERE, "strata.json"), "w"), indent=2)
    log("strata " + json.dumps(summ))


def _gen(smi):
    from casmi.generate import edit_products
    try:
        return smi, edit_products(smi)
    except Exception:
        return smi, []


def _fpk(smi):
    from casmi.fingerprints import morgan_fp_bytes
    from casmi.identity import canonicalize_smiles_to_ik14
    try:
        b = morgan_fp_bytes(smi)
    except Exception:
        b = None
    try:
        o = canonicalize_smiles_to_ik14(smi)
    except Exception:
        o = None
    return smi, b, o


def stage_reach(log, workers):
    from casmi.fpmodel import encode
    cem, tj = load_ce()
    pj = json.load(open(f"{OUT}/pool_emb.json"))
    if pj["ce_model_sha256"] != tj["ce_model_sha256"]:
        raise SystemExit("pool embeddings are stale")
    E = np.load(f"{OUT}/pool_emb.npy").astype(np.float32)
    P = pool()
    R = pickle.load(open(f"{OUT}/e11_strata.pkl", "rb"))
    answers, q, nm = queries()
    St = {n: np.load(f"{C22}/store_{n}.npy", mmap_mode="r") for n in ("off", "mz", "w", "pmz", "pos", "acode")}
    off, smz, sw = np.asarray(St["off"]), St["mz"], St["w"]
    spmz, spos, sac = np.asarray(St["pmz"]), np.asarray(St["pos"]), np.asarray(St["acode"]).astype(np.int64)
    mass, order = P["mass"], np.argsort(P["mass"])
    smass = mass[order]
    seeds, qe = {}, {}
    for k in answers:
        if k not in q:
            continue
        qv = cem.query(encode(off, smz, sw, spmz, spos, sac, np.array(sorted(q[k]), np.int64)))
        qe[k] = qv
        m = nm[k]
        a, b = np.searchsorted(smass, [m - SEED_DA, m + SEED_DA])
        idx = order[a:b]
        cos = E[idx] @ qv
        for s in STRATA:
            ok = ~np.isin(idx, R[k][s[4:]])
            top = idx[ok][np.argsort(-cos[ok], kind="stable")[:K_SEEDS]]
            seeds[(k, s)] = top
    uniq = sorted({P["smiles"][i] for v in seeds.values() for i in v})
    log(f"generating from {len(uniq)} unique seeds")
    t0 = time.time()
    with Pool(workers) as pl:
        G = dict(pl.imap_unordered(_gen, uniq, chunksize=16))
    log(f"generation {time.time() - t0:.0f}s, {sum(len(v) for v in G.values())} products")
    fast_pool = np.array(P["fast"], dtype=object)
    cand_prod = {}
    for (k, s), top in seeds.items():
        m = nm[k]; lo, hi = m * (1 - PPM * 1e-6), m * (1 + PPM * 1e-6)
        a, b = np.searchsorted(smass, [lo, hi])
        win = order[a:b]; win = win[~np.isin(win, R[k][s[4:]])]
        taken = set(fast_pool[win].tolist()) | {P["fast"][i] for i in top}
        prods = {}
        for i in top:
            for rule, psmi, pm, pk in G[P["smiles"][i]]:
                if lo <= pm <= hi and pk not in taken and pk not in prods:
                    prods[pk] = (psmi, rule)
        cand_prod[(k, s)] = prods
    psmis = sorted({v[0] for d in cand_prod.values() for v in d.values()})
    log(f"fingerprinting {len(psmis)} in-window products")
    with Pool(workers) as pl:
        FK = {smi: (b, o) for smi, b, o in pl.imap_unordered(_fpk, psmis, chunksize=64)}
    res, rows = {s: [] for s in STRATA}, []
    hits_rule = {s: {} for s in STRATA}
    for (k, s), prods in cand_prod.items():
        items = [(pk, v[0], v[1]) for pk, v in prods.items() if FK[v[0]][0] is not None]
        if items:
            bits = np.unpackbits(np.frombuffer(b"".join(FK[x[1]][0] for x in items), np.uint8).reshape(len(items), 256), axis=1).astype(np.float32)
            c = cem.embed_molecules(bits) @ qe[k]
            kept = [items[i] for i in np.argsort(-c, kind="stable")[:CAP]]
        else:
            kept = []
        hit = [x for x in kept if FK[x[1]][1] == k]
        any_hit = [x for x in items if FK[x[1]][1] == k]
        res[s].append(bool(hit))
        if hit:
            hits_rule[s][hit[0][2]] = hits_rule[s].get(hit[0][2], 0) + 1
        rows.append({"stratum": s, "answer": k, "seeds": len(seeds[(k, s)]), "in_window_products": len(items), "kept": len(kept),
                     "reachable": int(bool(hit)), "reachable_before_cap": int(bool(any_hit))})
    out = {"config_sha256": sha(os.path.join(HERE, "config.json")), "ce_model_sha256": tj["ce_model_sha256"],
           "queries": len(qe), "molecules": len(answers),
           "strata": {s: {"reachable_share": float(np.mean(v)), "reachable": int(np.sum(v)), "n": len(v),
                          "reachable_before_cap": int(sum(r["reachable_before_cap"] for r in rows if r["stratum"] == s)),
                          "kept_products_median": float(np.median([r["kept"] for r in rows if r["stratum"] == s])),
                          "hits_by_rule": hits_rule[s]} for s, v in res.items()},
           "gate": {"stratum": "E11_Q070", "threshold": GATE}}
    out["gate"]["share"] = out["strata"]["E11_Q070"]["reachable_share"]
    out["gate"]["passed"] = out["gate"]["share"] >= GATE
    json.dump(out, open(os.path.join(HERE, "reach.json"), "w"), indent=2)
    with open(os.path.join(HERE, "reach_per_molecule.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    log("reach " + json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["embed", "sets", "reach"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    lp = os.path.join(HERE, f"{a.stage}.log")
    def log(m):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
        print(line, flush=True); open(lp, "a", encoding="utf-8").write(line + "\n")
    {"embed": stage_embed, "sets": stage_sets}.get(a.stage, lambda l: stage_reach(l, a.workers))(log)


if __name__ == "__main__":
    main()
