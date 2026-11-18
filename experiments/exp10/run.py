"""exp10: PubChem candidates on top of the sub002 ranker; choose the NP threshold by downstream MRR@25. See config.json.

Run from the project root:  python experiments/exp10/run.py [--workers 6] [--limit N]
Caches (git-ignored) in data/processed/exp10/: pubchem_candidates.parquet, scored_<set>.pkl, pubchem_fp.npz, keys.json.
Writes experiments/exp10/{results.json, per_molecule.csv} (or experiments/exp10/smoke/ with --limit).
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
CACHE = "data/processed/exp10"
STAGE3 = "data/external/pubchem/stage3"
LAM = 1.5
SETS = ["e180_class1", "np_class1", "rare_np_class2", "np_class2", "pc_gap"]


def build_pubchem_candidates(path: str, log) -> None:
    """One row per fast InChIKey14 (max NP score, then smallest CID), sorted by RDKit exact mass."""
    parts = []
    for p in sorted(x for x in os.listdir(STAGE3) if x.endswith(".parquet")):
        t = pq.read_table(os.path.join(STAGE3, p), columns=["cid", "smiles", "rdkit_mass", "np_score", "fast_ik14"])
        parts.append(t.filter(pc.is_valid(t["fast_ik14"])))
    t = pa.concat_tables(parts).combine_chunks()
    del parts
    codes = pc.dictionary_encode(t["fast_ik14"]).combine_chunks().indices.to_numpy()
    o = np.lexsort((t["cid"].to_numpy(), -t["np_score"].to_numpy(), codes))
    first = np.ones(len(o), dtype=bool)
    first[1:] = codes[o[1:]] != codes[o[:-1]]
    keep = o[first]
    keep = keep[np.argsort(t["rdkit_mass"].to_numpy()[keep], kind="stable")]
    out = t.take(pa.array(keep)).rename_columns(["cid", "smiles", "mass", "np_score", "fast_ik14"])
    pq.write_table(out, path + ".tmp", compression="zstd")
    os.replace(path + ".tmp", path)
    log(f"PubChem candidates: {t.num_rows:,} keyed rows -> {out.num_rows:,} distinct fast keys")


def _official(smi: str):
    from casmi.identity import canonicalize_smiles_to_ik14
    try:
        return canonicalize_smiles_to_ik14(smi)
    except Exception:
        return None


def _comp(smi: str):
    from casmi.identity import heavy_atom_composition
    try:
        return heavy_atom_composition(smi)
    except Exception:
        return None


def paired_se(a: dict, b: dict) -> float:
    d = np.array([(1 / a[k] if a[k] and a[k] <= 25 else 0) - (1 / b[k] if b[k] and b[k] <= 25 else 0) for k in a])
    return float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import rdkit

    from casmi.evaluation import official_mrr, peak_memory_mb, summarize
    from casmi.fingerprints import morgan_fp_bytes
    from casmi.pipeline2 import Config, merge, score_candidates, score_external
    from casmi.splits import load_query_set
    from run import query_table  # exp05 helper (reads query spectra from train.parquet)

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    sfx = f".limit{args.limit}" if args.limit else ""
    out_dir = os.path.join(HERE, "smoke") if args.limit else HERE
    os.makedirs(out_dir, exist_ok=True)

    # ---- 1. score training + COCONUT candidates (and keep spectral neighbours) -------------------
    scored, answers, mols_of = {}, {}, {}
    for name in SETS:
        qs = load_query_set(name, CFG["split_version"])
        ans = qs.answers
        keep = sorted(ans)[: args.limit] if args.limit else sorted(ans)
        answers[name] = {k: ans[k] for k in keep}
        cpath = os.path.join(CACHE, f"scored_{name}{sfx}.pkl")
        if os.path.exists(cpath):
            scored[name] = pickle.load(open(cpath, "rb"))
            log(f"{name}: cached scores")
            continue
        q = qs.queries.filter(pa.array([k in answers[name] for k in qs.queries["scoring_ik14"].to_pylist()]))
        rid = np.array(sorted(q["row_id"].to_pylist()), dtype=np.int64)
        test = query_table(rid, dict(zip(q["row_id"].to_pylist(), q["scoring_ik14"].to_pylist())))
        scored[name] = score_candidates(test, TRAIN, ASSETS, Config(), reference_row_mask=qs.reference_mask,
                                        log=lambda s, n=name: print(f"    {n} {s}", flush=True))
        pickle.dump(scored[name], open(cpath + ".tmp", "wb"))
        os.replace(cpath + ".tmp", cpath)
        log(f"{name}: scored {len(scored[name])} molecules")

    # ---- 2. regression: PubChem off must reproduce exp05 (sub002) exactly -------------------------
    regression = {}
    for name in ("e180_class1", "np_class1", "rare_np_class2", "np_class2"):
        old_p = f"data/processed/exp05_scored_{name}.pkl"
        if not os.path.exists(old_p):
            regression[name] = "exp05 cache missing"
            continue
        old = pickle.load(open(old_p, "rb"))
        new = scored[name]
        common = sorted(set(new) & set(old))
        a = merge({k: old[k] for k in common}, LAM)
        b = merge({k: new[k] for k in common}, LAM)
        regression[name] = {"n": len(common), "identical": a == b}
        log(f"regression {name}: {regression[name]}")
        del old

    # ---- 3. PubChem candidates in the query windows, with fingerprints -----------------------------
    cand_path = os.path.join(CACHE, "pubchem_candidates.parquet")
    if not os.path.exists(cand_path):
        build_pubchem_candidates(cand_path, log)
    pm = pq.read_table(cand_path, columns=["mass"])["mass"].to_numpy()
    idx = set()
    for name in SETS:
        for d in scored[name].values():
            m = d["mass"]
            if math.isfinite(m):
                a, b = np.searchsorted(pm, [m * (1 - 1e-5), m * (1 + 1e-5)])
                idx.update(range(int(a), int(b)))
    idx = np.array(sorted(idx), dtype=np.int64)
    sub = pq.read_table(cand_path).take(pa.array(idx))
    del pm
    log(f"PubChem: {len(idx):,} candidates in the union of query windows")
    fp_path = os.path.join(CACHE, f"pubchem_fp{sfx}.npz")
    if os.path.exists(fp_path) and np.array_equal(np.load(fp_path)["idx"], idx):
        fp = np.load(fp_path)["fp"]
    else:
        with Pool(args.workers) as pool:
            raw = pool.map(morgan_fp_bytes, sub["smiles"].to_pylist(), chunksize=1024)
        fp = np.frombuffer(b"".join(raw), dtype=np.uint8).reshape(-1, 256)
        np.savez(fp_path, idx=idx, fp=fp)
        log("fingerprints computed")
    e_mass = sub["mass"].to_numpy()
    e_fast, e_smi, e_np = sub["fast_ik14"].to_pylist(), sub["smiles"].to_pylist(), sub["np_score"].to_numpy()
    external = {name: score_external(scored[name], e_mass, e_fast, e_smi, fp, e_np) for name in SETS}
    log("PubChem candidates scored")

    # ---- 4. ranks on the grid (top 25), with official keys where needed ---------------------------
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    keys_path = os.path.join(CACHE, "official_keys.json")
    extra_keys = json.load(open(keys_path)) if os.path.exists(keys_path) else {}
    taus = [math.inf if t == "off" else float(t) for t in CFG["grid"]["tau"]]
    configs = [(t, mu) for t in taus for mu in (CFG["grid"]["mu"] if math.isfinite(t) else [1.0])]
    ranked = {(name, t, mu): merge(scored[name], LAM, external=external[name], ext_mu=mu, ext_tau=t)
              for name in SETS for t, mu in configs}
    # candidate SMILES that might be an answer: not a training candidate, not in the cache, same heavy-atom composition
    ans_comp_smi = {}
    need = set()
    for (name, _, _), r in ranked.items():
        for mid, lst in r.items():
            need.update(smi for kind, _, smi in lst if kind != "train" and smi not in key_cache and smi not in extra_keys)
    need = sorted(need)
    with Pool(args.workers) as pool:
        comps = dict(zip(need, pool.map(_comp, need, chunksize=256)))
        ac = {}
        for name in SETS:
            for mid, smi in answers[name].items():
                ac[(name, mid)] = _comp(smi)
        same = sorted({smi for (name, _, _), r in ranked.items() for mid, lst in r.items()
                       for kind, _, smi in lst if smi in comps and comps[smi] is not None and comps[smi] == ac[(name, mid)]})
        log(f"official keys needed for {len(same):,} same-composition candidates")
        extra_keys.update(zip(same, pool.map(_official, same, chunksize=16)))
    json.dump(extra_keys, open(keys_path, "w"))

    def ranks(name, t, mu):
        r = {}
        for mid, lst in ranked[(name, t, mu)].items():
            pos = None
            for i, (kind, ident, smi) in enumerate(lst, 1):
                key = ident if kind == "train" else key_cache.get(smi, extra_keys.get(smi))
                if key == mid:
                    pos = i
                    break
            r[mid] = pos
        return r

    W = CFG
    allr = {(name, t, mu): ranks(name, t, mu) for name in SETS for t, mu in configs}
    lab = lambda t, mu: "off" if not math.isfinite(t) else f"tau={t:g},mu={mu:g}"
    obj = lambda g, wc=0.5: 0.2 * g["e180_class1"]["mrr@25"] + 0.8 * (wc * g["rare_np_class2"]["mrr@25"] + (1 - wc) * g["pc_gap"]["mrr@25"])
    results = {"config": CFG, "limit": args.limit, "regression": regression, "grid": {}}
    for t, mu in configs:
        g = {name: summarize(allr[(name, t, mu)]) for name in SETS}
        g["objective"] = obj(g)
        g["objective_0.7_0.3"] = obj(g, 0.7)
        g["objective_0.3_0.7"] = obj(g, 0.3)
        results["grid"][lab(t, mu)] = g
        log(f"{lab(t, mu):18s} obj={g['objective']:.4f} " + json.dumps({n: round(g[n]["mrr@25"], 4) for n in SETS}))
    best = max(configs, key=lambda c: results["grid"][lab(*c)]["objective"])
    off = (math.inf, 1.0)
    results["selected"] = lab(*best)
    se = {name: paired_se(allr[(name, *best)], allr[(name, *off)]) for name in SETS}
    se_obj = math.sqrt((0.2 * se["e180_class1"]) ** 2 + (0.4 * se["rare_np_class2"]) ** 2 + (0.4 * se["pc_gap"]) ** 2)
    gain = results["grid"][lab(*best)]["objective"] - results["grid"]["off"]["objective"]
    np1_cost = results["grid"]["off"]["np_class1"]["mrr@25"] - results["grid"][lab(*best)]["np_class1"]["mrr@25"]
    results["selected_vs_off"] = {"objective_gain": gain, "objective_se_paired": se_obj, "per_set_se": se,
                                  "np_class1_cost": np1_cost,
                                  "decision_rule_met": bool(gain > 2 * se_obj and np1_cost <= 0.03)}
    log(f"selected {lab(*best)}: gain {gain:+.4f} (SE {se_obj:.4f}); np_class1 cost {np1_cost:+.4f}")

    # coverage: is the answer anywhere in the pool (fast key equals one of the answer's standard InChIKey14s)?
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    cov = {}
    for name in SETS:
        c = {"coconut": 0, **{lab(t, 1.0).split(",")[0]: 0 for t in taus if math.isfinite(t)}}
        for mid, d in scored[name].items():
            a = iks.get(mid, set())
            if any(f in a for f, *_ in d["coconut"]):
                c["coconut"] += 1
            for t in taus:
                if math.isfinite(t) and any(f in a and nps >= t for f, _, _, _, nps in external[name].get(mid, ())):
                    c[lab(t, 1.0).split(",")[0]] += 1
        cov[name] = {k: round(v / len(scored[name]), 4) for k, v in c.items()}
    results["answer_in_pool_by_fast_key"] = cov
    log("coverage " + json.dumps(cov))

    if not args.limit:
        results["official"] = {}
        for c in (best, off):
            for name in SETS:
                t1 = time.time()
                r = ranked[(name, *c)]
                mrr, _ = official_mrr({m: [s for _, _, s in v] for m, v in r.items()}, answers[name])
                results["official"][f"{lab(*c)} {name}"] = {"mrr@25": mrr, "key_based": results["grid"][lab(*c)][name]["mrr@25"],
                                                            "seconds": round(time.time() - t1, 1)}
                log(f"official {lab(*c)} {name}: {mrr:.4f}")

    rows = []
    for name in SETS:
        for mid, d in scored[name].items():
            top = ranked[(name, *best)][mid]
            rows.append({"query_set": name, "scoring_ik14": mid, "rank_off": allr[(name, *off)][mid] or "",
                         "rank_selected": allr[(name, *best)][mid] or "", "n_train": len(d["train"]),
                         "n_coconut": len(d["coconut"]), "n_pubchem": len(external[name].get(mid, ())),
                         "n_selected_kinds": json.dumps({k: sum(1 for x in top if x[0] == k) for k in ("train", "coconut", "external")})})
    with open(os.path.join(out_dir, "per_molecule.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    results["runtime_seconds"] = round(time.time() - t0, 1)
    results["peak_memory_mb"] = round(peak_memory_mb(), 1)
    results["versions"] = {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__}
    results["inputs"] = {"splits": json.load(open(f"data/processed/splits_{CFG['split_version']}/manifest.json"))["outputs"],
                         "pubchem_stage3_signature": json.load(open("data/external/pubchem/stage3_manifest.json"))["signature"],
                         "pubchem_candidates_in_windows": int(len(idx))}
    json.dump(results, open(os.path.join(out_dir, "results.json"), "w"), indent=2, default=str)
    log("done")


if __name__ == "__main__":
    main()
