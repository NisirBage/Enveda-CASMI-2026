"""exp08: calibrate a formula-only prefilter on COCONUT, then measure the PubChem reduction. See config.json (pre-registered).

Run from the project root:  python experiments/exp08/run.py [--workers 4]
Writes experiments/exp08/{results.json, prefilter_rules.json, run.log}.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
CFG = json.load(open(os.path.join(HERE, "config.json")))
SEED = CFG["seed"]
PUB = "data/external/pubchem/stage2"


def _formula(smi: str):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, None
    return CalcMolFormula(m), ExactMolWt(m)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    from casmi.evaluation import peak_memory_mb
    from casmi.pubchem_filter import FEATURES, TWO_SIDED, formula_features, passes_prefilter, stage1_reason

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}", flush=True)

    # ---- COCONUT reference, conditioned on stages 1-2 ----------------------------------------
    co = pq.read_table("data/processed/submission_bundle_v2/coconut.parquet", columns=["smiles", "fast_ik14"]).to_pydict()
    with Pool(args.workers) as pool:
        fm = pool.map(_formula, co["smiles"], chunksize=512)
    ref = []
    for smi, fk, (f, m) in zip(co["smiles"], co["fast_ik14"], fm):
        if f is None or "." in smi or stage1_reason(f, m) is not None:
            continue
        feat = formula_features(f)
        if feat is None:
            continue
        half = int.from_bytes(hashlib.sha1(f"{SEED}:{fk}".encode()).digest()[:8], "big") % 2
        ref.append((half, feat))
    A = [f for h, f in ref if h == 0]
    B = [f for h, f in ref if h == 1]
    log(f"COCONUT: {len(co['smiles']):,} parents; {len(ref):,} pass stages 1-2 (A {len(A):,}, B {len(B):,})")

    def bounds_at(q):
        b = {}
        for k in FEATURES:
            v = np.array([f[k] for f in A], dtype=float)
            lo = float(np.percentile(v, 100 - q)) if k in TWO_SIDED else None
            b[k] = [lo, float(np.percentile(v, q))]
        return b

    keep = lambda feats, b: float(np.mean([passes_prefilter(f, b) for f in feats])) if feats else float("nan")
    scan = {}
    chosen = None
    for q in [99.0, 99.5, 99.8, 99.9, 99.95, 99.99]:
        b = bounds_at(q)
        ra = keep(A, b)
        scan[str(q)] = {"retention_A": round(ra, 5)}
        log(f"q={q}: retention on A = {ra:.4f}")
        if chosen is None and ra >= CFG["target_retention"]:
            chosen = (q, b)
    q, b = chosen
    json.dump({"quantile": q, "bounds": b, "source": "exp08 (calibrated on COCONUT half A)"},
              open(os.path.join(HERE, "prefilter_rules.json"), "w"), indent=2)
    log(f"chosen q = {q}; bounds: " + json.dumps({k: [None if v[0] is None else round(v[0], 3), round(v[1], 3)] for k, v in b.items()}))

    # ---- checks (reported, not used for selection) -------------------------------------------
    checks = {"coconut_A": keep(A, b), "coconut_B_holdout": keep(B, b)}
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "molecular_formula", "exact_mass", "normalized_smiles"]).to_pydict()
    folds = pq.read_table("data/processed/splits_v4/molecule_folds.parquet", columns=["scoring_ik14", "np_score"]).to_pydict()
    nps = dict(zip(folds["scoring_ik14"], folds["np_score"]))
    libs = dict(zip(*[pq.read_table("data/interim/molecules.parquet", columns=[c])[c].to_pylist() for c in ("scoring_ik14", "libs")]))
    seen, pub_all, pub_np0, pub_np1 = set(), [], [], []
    for k, f, m, smi in zip(st["scoring_ik14"], st["molecular_formula"], st["exact_mass"], st["normalized_smiles"]):
        if k in seen or "." in smi or not f or stage1_reason(f, m) is not None:
            continue
        seen.add(k)
        if any(l in ("enveda-180", "enveda-np-examples") for l in libs[k]):
            continue
        feat = formula_features(f)
        pub_all.append(feat)
        if nps.get(k, -9) >= 0:
            pub_np0.append(feat)
        if nps.get(k, -9) >= 1:
            pub_np1.append(feat)
    checks.update({"train_public_all": keep(pub_all, b), "train_public_np_ge0": keep(pub_np0, b),
                   "train_public_np_ge1": keep(pub_np1, b)})
    fstr = dict(zip(st["scoring_ik14"], st["molecular_formula"]))
    found = [r["scoring_ik14"] for r in csv.DictReader(open("experiments/exp06b/lookups.csv")) if r["status"] == "found"]
    g = [passes_prefilter(formula_features(fstr[k]), b) for k in found]
    checks["exp06b_found_gap_87"] = {"kept": int(sum(g)), "n": len(g), "share": round(sum(g) / len(g), 4)}
    checks_n = {"coconut_A": len(A), "coconut_B_holdout": len(B), "train_public_all": len(pub_all),
                "train_public_np_ge0": len(pub_np0), "train_public_np_ge1": len(pub_np1)}
    for k, v in checks.items():
        log(f"check {k}: {v}")

    # ---- PubChem reduction (streamed) --------------------------------------------------------
    total = kept = 0
    reasons = {k: 0 for k in FEATURES}
    for p in sorted(os.listdir(PUB)):
        formulas = pq.read_table(os.path.join(PUB, p), columns=["formula"])["formula"].to_pylist()
        cache = {}
        for f in formulas:
            r = cache.get(f)
            if r is None:
                feat = formula_features(f)
                fails = [k for k, (lo, hi) in b.items() if feat is None or feat[k] > hi or (lo is not None and feat[k] < lo)]
                r = cache[f] = (not fails, fails)
            total += 1
            if r[0]:
                kept += 1
            else:
                for k in r[1]:
                    reasons[k] += 1
    est = json.load(open("data/external/pubchem/stage3_benchmark.json"))
    ms = est["wall_ms_per_structure_4workers"]
    hours = kept * ms / 1000 / 3600
    res = {"config": CFG, "chosen_quantile": q, "bounds": b, "quantile_scan": scan,
           "checks": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in checks.items()}, "check_sizes": checks_n,
           "pubchem": {"stage2_total": total, "kept": kept, "share_kept": round(kept / total, 5),
                       "fails_by_feature_nonexclusive": reasons},
           "stage3_estimate_hours_4workers": round(hours, 2), "stage3_estimate_hours_conservative_x1.3": round(hours * 1.3, 2),
           "benchmark_ms_per_structure": ms, "peak_memory_mb": round(peak_memory_mb(), 1),
           "runtime_seconds": round(time.time() - t0, 1)}
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2)
    log(f"PubChem: kept {kept:,} of {total:,} ({kept/total:.1%}); stage 3 ~{hours:.1f} h (conservative {hours*1.3:.1f} h)")


if __name__ == "__main__":
    main()
