"""Benchmark the planned PubChem stage 3 (RDKit) on a representative sample, before running it on all stage-2 survivors.

Stage 3 per structure: MolFromSmiles -> RDKit NP-likeness score (Ertl, Contrib NP_Score) -> standard InChIKey first block
(fast key) -> exact mass. This script times exactly those operations with 4 workers on a fixed-seed sample drawn
uniformly across all stage-2 parts, then extrapolates conservatively.

Calibration (what a NP-likeness threshold would cost):
  - COCONUT 2026-11: a random sample of real natural products (share kept at each threshold)
  - exp06b's 87 gap structures that were found in PubChem. Caveat: they were selected with NP score >= 1.0, so they only
    say something about thresholds above 1.0. They're calibration evidence, not a test set.
  - rare_np_class2 isn't used here; it stays a separate evaluation set.

Usage:  python scripts/benchmark_pubchem_stage3.py [--n 20000] [--workers 4]
Writes data/external/pubchem/stage3_benchmark.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

D = "data/external/pubchem"
SEED = 20261116
THRESHOLDS = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
_np = None


def _work(smi: str):
    global _np
    from rdkit import Chem, RDConfig, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt

    RDLogger.DisableLog("rdApp.*")
    if _np is None:
        sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
        import npscorer

        _np = (npscorer, npscorer.readNPModel())
    t = time.perf_counter()
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None, None, None, time.perf_counter() - t
        nps = float(_np[0].scoreMol(m, _np[1]))
        ik = Chem.MolToInchiKey(m)[:14]
        mw = ExactMolWt(m)
        return nps, ik, mw, time.perf_counter() - t
    except Exception:
        return None, None, None, time.perf_counter() - t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    import rdkit
    from casmi.evaluation import peak_memory_mb

    man = json.load(open(os.path.join(D, "stage2_manifest.json")))
    total = man["stage2"]["kept"]
    parts = sorted(os.listdir(os.path.join(D, "stage2")))
    rng = np.random.default_rng(SEED)
    sizes = [pq.ParquetFile(os.path.join(D, "stage2", p)).metadata.num_rows for p in parts]
    picks = np.sort(rng.choice(sum(sizes), size=args.n, replace=False))
    smiles, start, j = [], 0, 0
    for p, n in zip(parts, sizes):
        sel = picks[(picks >= start) & (picks < start + n)] - start
        if len(sel):
            col = pq.read_table(os.path.join(D, "stage2", p), columns=["smiles"])["smiles"]
            smiles += col.take(sel).to_pylist()
        start += n

    # scaling: 1 worker on the first 2,000 sampled structures (same order), then the full sample with N workers
    sub = smiles[:2000]
    t1 = time.time()
    with Pool(1) as pool:
        pool.map(_work, sub, chunksize=64)
    wall1 = time.time() - t1
    t1 = time.time()
    with Pool(args.workers) as pool:
        pool.map(_work, sub, chunksize=64)
    wallN_sub = time.time() - t1

    t0 = time.time()
    with Pool(args.workers) as pool:
        res = pool.map(_work, smiles, chunksize=64)
    wall = time.time() - t0
    nps = np.array([r[0] if r[0] is not None else np.nan for r in res])
    secs = np.array([r[3] for r in res])
    fail = int(np.isnan(nps).sum())
    per_struct_wall = wall / len(smiles)

    # calibration sets
    co = pq.read_table("data/processed/submission_bundle_v2/coconut.parquet", columns=["smiles"])["smiles"].to_pylist()
    co = [co[i] for i in np.random.default_rng(SEED).choice(len(co), 5000, replace=False)]
    with Pool(args.workers) as pool:
        co_np = np.array([r[0] if r[0] is not None else np.nan for r in pool.map(_work, co, chunksize=64)])
    rep = dict(zip(*[pq.read_table("data/interim/molecules.parquet", columns=[c])[c].to_pylist()
                     for c in ("scoring_ik14", "rep_smiles")]))
    found = [r["scoring_ik14"] for r in csv.DictReader(open("experiments/exp06b/lookups.csv")) if r["status"] == "found"]
    with Pool(args.workers) as pool:
        gap_np = np.array([r[0] for r in pool.map(_work, [rep[k] for k in found])], dtype=float)

    share = lambda a, t: round(float(np.nanmean(a >= t)), 4)
    est_hours = total * per_struct_wall / 3600
    out = {
        "stage2_survivors": total, "sample_n": len(smiles), "seed": SEED, "workers": args.workers,
        "rdkit_failures_in_sample": fail,
        "wall_seconds_sample": round(wall, 1), "wall_ms_per_structure_4workers": round(per_struct_wall * 1000, 3),
        "scaling_2000": {"wall_1_worker_s": round(wall1, 1), f"wall_{args.workers}_workers_s": round(wallN_sub, 1),
                         "speedup": round(wall1 / wallN_sub, 2)},
        "effective_parallelism": round(float(secs.sum()) / wall, 2),
        "cpu_ms_per_structure": {"median": round(float(np.median(secs)) * 1000, 3), "mean": round(float(secs.mean()) * 1000, 3),
                                 "p99": round(float(np.percentile(secs, 99)) * 1000, 2), "max": round(float(secs.max()), 2)},
        "estimated_full_stage3_hours_4workers": round(est_hours, 2),
        "estimated_full_stage3_hours_conservative_x1.3": round(est_hours * 1.3, 2),
        "np_score_quantiles_pubchem": {q: round(float(np.nanpercentile(nps, q)), 3) for q in (5, 25, 50, 75, 95)},
        "share_kept_by_threshold": {
            str(t): {"pubchem_sample": share(nps, t), "est_pubchem_structures": int(share(nps, t) * total),
                     "coconut_sample": share(co_np, t), "exp06b_found_gap_87": share(gap_np, t)}
            for t in THRESHOLDS},
        "calibration_caveat": "exp06b gap structures were selected with NP score >= 1.0 (as computed on the training rep SMILES), so their retention is ~1 for thresholds <= 1.0 by construction",
        "n_exp06b_found": len(found),
        "peak_memory_mb": round(peak_memory_mb(), 1),
        "versions": {"python": platform.python_version(), "rdkit": rdkit.__version__},
    }
    json.dump(out, open(os.path.join(D, "stage3_benchmark.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
