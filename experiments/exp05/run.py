"""exp05: validate the sub002 system (casmi.pipeline2) and select lambda. See config.json (pre-registered).

Run from the project root:  python experiments/exp05/run.py [--limit N]
Writes experiments/exp05/{results.json, per_molecule.csv, run.log}. Scored candidates are cached per query set in
data/processed/exp05_scored_<set>.pkl, so the lambda grid and official scoring don't redo the expensive part.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import platform
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

CFG = json.load(open(os.path.join(HERE, "config.json")))
TRAIN = "data/raw/train.parquet"
ASSETS = "data/processed/submission_bundle_v2"


def query_table(row_ids: np.ndarray, mol_of: dict[int, str]) -> pa.Table:
    pf = pq.ParquetFile(TRAIN, memory_map=True, pre_buffer=False, buffer_size=8 << 20)
    cols = ["ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode", "precursor_mz"]
    parts, start = [], 0
    for rg in range(pf.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        lo, hi = np.searchsorted(row_ids, [start, start + n])
        if hi > lo:
            t = pf.read_row_group(rg, columns=cols).take(pa.array(row_ids[lo:hi] - start))
            parts.append(t.append_column("row_id", pa.array(row_ids[lo:hi])))
        start += n
    t = pa.concat_tables(parts)
    return t.append_column("molecule_id", pa.array([mol_of[r] for r in t["row_id"].to_pylist()]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import rdkit

    from casmi.evaluation import official_mrr, peak_memory_mb, summarize
    from casmi.pipeline2 import Config, merge, score_candidates
    from casmi.splits import load_query_set

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    sets = CFG["query_sets"]["class1"] + CFG["query_sets"]["class2"]
    suffix = f".limit{args.limit}" if args.limit else ""
    out_dir = HERE if not args.limit else os.path.join(HERE, "smoke")
    os.makedirs(out_dir, exist_ok=True)

    scored_all, answers_all = {}, {}
    for name in sets:
        qs = load_query_set(name, CFG["split_version"])
        answers = qs.answers
        mols = sorted(answers)[: args.limit] if args.limit else sorted(answers)
        answers = {k: answers[k] for k in mols}
        cache = f"data/processed/exp05_scored_{name}{suffix}.pkl"
        if os.path.exists(cache):
            scored = pickle.load(open(cache, "rb"))
            log(f"{name}: loaded cached scores")
        else:
            q = qs.queries.filter(pa.array([k in answers for k in qs.queries["scoring_ik14"].to_pylist()]))
            rid = np.array(sorted(q["row_id"].to_pylist()), dtype=np.int64)
            test = query_table(rid, dict(zip(q["row_id"].to_pylist(), q["scoring_ik14"].to_pylist())))
            scored = score_candidates(test, TRAIN, ASSETS, Config(), reference_row_mask=qs.reference_mask,
                                      log=lambda s, n=name: print(f"    {n} {s}", flush=True))
            pickle.dump(scored, open(cache, "wb"))
            log(f"{name}: scored {len(scored)} molecules")
        scored_all[name], answers_all[name] = scored, answers

    def ranks(name, lam):
        r = {}
        for mid, lst in merge(scored_all[name], lam, n=10**6).items():
            pos = None
            for i, (kind, ident, smi) in enumerate(lst, 1):
                key = ident if kind == "train" else key_cache.get(smi)
                if key == mid:
                    pos = i
                    break
            r[mid] = pos
        return r

    results = {"config": CFG, "limit": args.limit, "grid": {}}
    for lam in CFG["lambda_grid"]:
        g = {name: summarize(ranks(name, lam)) for name in sets}
        g["objective"] = 0.2 * g["e180_class1"]["mrr@25"] + 0.8 * g["rare_np_class2"]["mrr@25"]
        results["grid"][str(lam)] = g
        log(f"lambda={lam}: objective={g['objective']:.4f} " + json.dumps({n: round(g[n]["mrr@25"], 4) for n in sets}))
    best = max(CFG["lambda_grid"], key=lambda l: results["grid"][str(l)]["objective"])
    results["selected_lambda"] = best
    log(f"selected lambda = {best}")

    # baselines on the same candidates: class-1 only (lambda = 0: COCONUT never ahead of training candidates)
    results["class1_only"] = {name: summarize(ranks(name, 0.0)) for name in sets}

    rows = []
    if not args.limit:
        results["official"] = {}
        for name in sets:
            t1 = time.time()
            ranked = merge(scored_all[name], best)
            off, off_r = official_mrr({m: [s for _, _, s in v] for m, v in ranked.items()}, answers_all[name])
            results["official"][name] = {"mrr@25": off, "seconds": round(time.time() - t1, 1)}
            log(f"official {name}: {off:.4f}")
    rk = {name: ranks(name, best) for name in sets}
    for name in sets:
        for mid, d in scored_all[name].items():
            top = merge({mid: d}, best)[mid]
            rows.append({"query_set": name, "scoring_ik14": mid, "rank": rk[name][mid] or "",
                         "n_train_cands": len(d["train"]), "n_coconut_cands": len(d["coconut"]),
                         "top1_kind": top[0][0] if top else "",
                         "best_s1": round(max((x[2] for x in d["train"]), default=0.0), 4),
                         "best_s2": round(max((x[2] for x in d["coconut"]), default=0.0), 4)})
    with open(os.path.join(out_dir, "per_molecule.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    results["runtime_seconds"] = round(time.time() - t0, 1)
    results["peak_memory_mb"] = round(peak_memory_mb(), 1)
    results["versions"] = {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__}
    results["inputs"] = {"assets": json.load(open(f"{ASSETS}/assets_manifest.json"))["outputs"],
                         "splits": json.load(open(f"data/processed/splits_{CFG['split_version']}/manifest.json"))["outputs"]}
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    log("done")


if __name__ == "__main__":
    main()
