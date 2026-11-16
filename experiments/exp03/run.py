"""exp03: candidate-pool coverage with COCONUT for class-2/3 analogues. See config.json (pre-registered).

Run from the project root:  python experiments/exp03/run.py [--workers 4]
Writes experiments/exp03/{results.json, per_molecule.csv, run.log}; caches scoring keys of COCONUT candidates in
data/interim/coconut_scoring_keys.parquet (reused by later experiments).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from bisect import bisect_left, bisect_right
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

CFG = json.load(open(os.path.join(HERE, "config.json")))
KEY_CACHE = "data/interim/coconut_scoring_keys.parquet"


def _canon(smiles: str):
    from casmi.identity import canonicalize_smiles_to_ik14

    t = time.perf_counter()
    return smiles, canonicalize_smiles_to_ik14(smiles), time.perf_counter() - t


def _fast(smiles: str):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def mass_bin(m: float) -> str:
    for lo, hi in [(0, 250), (250, 400), (400, 600), (600, 2000)]:
        if lo <= m < hi:
            return f"{lo}-{hi}"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    import rdkit

    from casmi.candidates import CandidateIndex, molecule_neutral_masses
    from casmi.evaluation import peak_memory_mb
    from casmi.identity import heavy_atom_composition
    from casmi.splits import load_query_set

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)

    coco = pq.read_table("data/interim/coconut_structures.parquet",
                         columns=["smiles", "fast_ik14", "heavy_atom_composition", "exact_mass"])
    coco = coco.filter(pc.is_valid(coco["fast_ik14"]))
    order = np.argsort(coco["exact_mass"].to_numpy(), kind="stable")
    c_mass = coco["exact_mass"].to_numpy()[order].tolist()
    c_smiles = pc.take(coco["smiles"], pa.array(order)).to_pylist()
    c_fast = pc.take(coco["fast_ik14"], pa.array(order)).to_pylist()
    c_hac = pc.take(coco["heavy_atom_composition"], pa.array(order)).to_pylist()
    coco_fast_all = set(c_fast)
    del coco
    log(f"COCONUT: {len(c_mass):,} parseable entries, {len(coco_fast_all):,} distinct fast keys")

    key_cache: dict[str, str | None] = {}
    if os.path.exists(KEY_CACHE):
        kc = pq.read_table(KEY_CACHE)
        key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))

    sp = pq.read_table("data/interim/spectra_meta.parquet",
                       columns=["row_id", "scoring_ik14", "precursor_mz", "adduct", "ionization_mode", "ingest_lib"],
                       read_dictionary=["scoring_ik14", "adduct", "ionization_mode", "ingest_lib"]
                       ).unify_dictionaries().combine_chunks()
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles", "rep_exact_mass"])

    plans = {}
    to_canon: set[str] = set()
    for name in CFG["query_sets"]:
        qs = load_query_set(name, CFG["split_version"])
        ci = CandidateIndex(qs, sp, mol)
        ci.ref = None
        est = molecule_neutral_masses(sp.filter(pc.is_in(sp["row_id"], qs.queries["row_id"])))
        answers = qs.answers
        ans_fast = {k: _fast(s) for k, s in answers.items()}
        ans_hac = {k: ";".join(f"{e}{n}" for e, n in heavy_atom_composition(s)) for k, s in answers.items()}
        per = {}
        for k in answers:
            m = est[k]
            per[k] = {}
            for w in CFG["ppm_windows"]:
                lo, hi = m * (1 - w * 1e-6), m * (1 + w * 1e-6)
                a, b = bisect_left(c_mass, lo), bisect_right(c_mass, hi)
                per[k][w] = (a, b, ci.window(m, w))
            a, b, _ = per[k][max(CFG["ppm_windows"])]
            for i in range(a, b):  # same-composition candidates need an exact key check
                if c_hac[i] == ans_hac[k] and c_smiles[i] not in key_cache:
                    to_canon.add(c_smiles[i])
        plans[name] = dict(answers=answers, est=est, per=per, ans_fast=ans_fast, ans_hac=ans_hac, ci=ci)
        log(f"{name}: {len(answers)} molecules planned")

    log(f"canonicalizing {len(to_canon):,} same-composition COCONUT candidates ({args.workers} workers)")
    new = []
    with Pool(args.workers) as pool:
        for k, (s, key, dt) in enumerate(pool.imap_unordered(_canon, sorted(to_canon), chunksize=16), 1):
            key_cache[s] = key
            new.append((s, key, dt))
            if k % 5000 == 0:
                log(f"  {k:,}/{len(to_canon):,}")
    if new:
        kc_all = pa.table({"smiles": list(key_cache), "scoring_ik14": list(key_cache.values())})
        pq.write_table(kc_all, KEY_CACHE, compression="zstd")
    canon_secs = [d for *_, d in new]
    log("canonicalization done")

    results = {"config": CFG, "sets": {}, "coconut_entries": len(c_mass)}
    rows = []
    for name, p in plans.items():
        set_res = {"n": len(p["answers"]), "windows": {}}
        in_coco_any = 0
        for k in p["answers"]:
            in_coco_any += p["ans_fast"][k] in coco_fast_all
        set_res["answer_fast_key_anywhere_in_coconut"] = in_coco_any / len(p["answers"])
        for w in CFG["ppm_windows"]:
            cov_t, cov_c, cov_u, sizes_c, sizes_u = 0, 0, 0, [], []
            for k in p["answers"]:
                a, b, tw = p["per"][k][w]
                hit_t = k in set(tw)
                hit_c = any(c_hac[i] == p["ans_hac"][k] and key_cache.get(c_smiles[i]) == k for i in range(a, b))
                coco_new = {c_fast[i] for i in range(a, b)}
                n_union = len(tw) + len(coco_new)  # upper bound: train/COCONUT overlap isn't deduplicated here
                cov_t += hit_t
                cov_c += hit_c
                cov_u += hit_t or hit_c
                sizes_c.append(b - a)
                sizes_u.append(n_union)
                if w == CFG["primary_ppm_window"]:
                    rows.append({"query_set": name, "scoring_ik14": k, "mass": round(p["ci"].mass[k], 4),
                                 "mass_bin": mass_bin(p["ci"].mass[k]), "train_pool": len(tw), "coconut_pool": b - a,
                                 "answer_in_train_pool": hit_t, "answer_in_coconut_pool": hit_c,
                                 "answer_fast_key_in_coconut_any_mass": p["ans_fast"][k] in coco_fast_all})
            n = len(p["answers"])
            set_res["windows"][str(w)] = {
                "coverage_train": cov_t / n, "coverage_coconut": cov_c / n, "coverage_combined": cov_u / n,
                "coconut_pool_median": float(np.median(sizes_c)), "coconut_pool_p90": float(np.percentile(sizes_c, 90)),
                "coconut_pool_max": int(np.max(sizes_c)), "combined_pool_median_upper": float(np.median(sizes_u)),
            }
        results["sets"][name] = set_res
        w = str(CFG["primary_ppm_window"])
        log(f"{name}: " + json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in set_res["windows"][w].items()}))

    # coverage by mass bin at the primary window
    by_bin: dict[str, dict[str, list]] = {}
    for r in rows:
        by_bin.setdefault(r["query_set"], {}).setdefault(r["mass_bin"], []).append(r["answer_in_coconut_pool"])
    results["coconut_coverage_by_mass_bin"] = {s: {b: [len(v), round(float(np.mean(v)), 3)] for b, v in sorted(d.items())}
                                               for s, d in by_bin.items()}
    results["canonicalized_now"] = {"n": len(new), "mean_ms": round(float(np.mean(canon_secs)) * 1000, 1) if new else None}
    results["runtime_seconds"] = round(time.time() - t0, 1)
    results["peak_memory_mb"] = round(peak_memory_mb(), 1)
    results["versions"] = {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__}
    results["inputs"] = {"coconut_sha256": json.load(open("data/interim/coconut_manifest.json"))["input"]["sha256"],
                         "splits": json.load(open(f"data/processed/splits_{CFG['split_version']}/manifest.json"))["outputs"]}
    with open(os.path.join(HERE, "per_molecule.csv"), "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    log("done")


if __name__ == "__main__":
    main()
