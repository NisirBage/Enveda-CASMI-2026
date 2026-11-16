"""exp01 runner (also used by exp01b via `python experiments/exp01/run.py experiments/exp01b`): precursor-mass + adduct constrained candidate baseline. See config.json for the pre-registered design.

Run from the project root:  python experiments/exp01/run.py
Writes experiments/exp01/{results.json, per_molecule.csv, adduct_mass_check.csv}.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
import time
from bisect import bisect_left, bisect_right

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

import rdkit  # noqa: E402

from casmi.adducts import neutral_mass, ppm  # noqa: E402
from casmi.evaluation import key_ranks, official_mrr, peak_memory_mb, summarize  # noqa: E402
from casmi.splits import load_query_set  # noqa: E402

EXP_DIR = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else HERE
CFG = json.load(open(os.path.join(EXP_DIR, "config.json")))
SEED = CFG["seed"]
# "molecules_table": n_libs/n_spectra over ALL training spectra (exp01; leaks held-out rows into the prior).
# "reference": counted only over the query set's reference spectra (exp01b onward).
POP_SOURCE = CFG.get("popularity_source", "molecules_table")


def h(key: str) -> int:
    return int.from_bytes(hashlib.sha1(f"{SEED}:{key}".encode()).digest()[:8], "big")


def mass_bin(m: float) -> str:
    for lo, hi in [(0, 250), (250, 400), (400, 600), (600, 2000)]:
        if lo <= m < hi:
            return f"{lo}-{hi}"
    return "other"


def main() -> None:
    t0 = time.time()
    sp = pq.read_table("data/interim/spectra_meta.parquet",
                       columns=["row_id", "scoring_ik14", "precursor_mz", "adduct", "ionization_mode", "ingest_lib"])
    mol = pq.read_table("data/interim/molecules.parquet",
                        columns=["scoring_ik14", "rep_smiles", "rep_exact_mass", "n_libs", "n_spectra"])
    mkeys = np.array(mol["scoring_ik14"].to_pylist(), dtype=object)
    msmiles = dict(zip(mkeys, mol["rep_smiles"].to_pylist()))
    mmass = mol["rep_exact_mass"].to_numpy()
    mnlibs_all = mol["n_libs"].to_numpy()
    mnspec_all = mol["n_spectra"].to_numpy()
    kidx = {k: i for i, k in enumerate(mkeys)}

    results = {"config": CFG, "sets": {}}
    per_mol_rows = []
    adduct_check: dict[str, list[float]] = {}

    for qname in CFG["query_sets"]:
        qs = load_query_set(qname, CFG["split_version"])
        ref_mask = qs.reference_mask(sp["row_id"], sp["scoring_ik14"])
        ref_sp = sp.filter(pa.array(ref_mask))
        ref_keys = set(pc.unique(ref_sp["scoring_ik14"]).to_pylist())
        if POP_SOURCE == "reference":
            cnt = ref_sp.group_by("scoring_ik14", use_threads=False).aggregate(
                [("ingest_lib", "count_distinct"), ("row_id", "count")])
            mnlibs = np.zeros(len(mkeys), dtype=np.int64)
            mnspec = np.zeros(len(mkeys), dtype=np.int64)
            for k, nl, ns in zip(cnt["scoring_ik14"].to_pylist(), cnt["ingest_lib_count_distinct"].to_pylist(),
                                 cnt["row_id_count"].to_pylist()):
                mnlibs[kidx[k]] = nl
                mnspec[kidx[k]] = ns
        else:
            mnlibs, mnspec = mnlibs_all, mnspec_all
        pool_idx = np.array(sorted(kidx[k] for k in ref_keys), dtype=np.int64)
        order = np.argsort(mmass[pool_idx], kind="stable")
        pool_idx = pool_idx[order]
        pool_mass = mmass[pool_idx].tolist()

        qrows = sp.filter(pc.is_in(sp["row_id"], qs.queries["row_id"]))
        by_mol: dict[str, list[tuple[float, str, str]]] = {}
        for k, mz, ad, mode in zip(qrows["scoring_ik14"].to_pylist(), qrows["precursor_mz"].to_pylist(),
                                   qrows["adduct"].to_pylist(), qrows["ionization_mode"].to_pylist()):
            by_mol.setdefault(k, []).append((mz, ad, mode))

        answers = qs.answers
        est = {}
        for k, specs in by_mol.items():
            nms = [neutral_mass(mz, ad) for mz, ad, _ in specs]
            true_m = mmass[kidx[k]]
            for (mz, ad, _), nm in zip(specs, nms):
                adduct_check.setdefault(ad, []).append(ppm(nm, true_m))
            est[k] = float(np.nanmedian(nms))

        set_res = {"n_molecules": len(answers), "n_pool_structures": len(pool_idx), "windows": {}}
        for win in CFG["ppm_windows"]:
            cands = {}
            for k in answers:
                m = est[k]
                lo, hi = m * (1 - win * 1e-6), m * (1 + win * 1e-6)
                a, b = bisect_left(pool_mass, lo), bisect_right(pool_mass, hi)
                cands[k] = pool_idx[a:b]
            win_res = {"pool_size_median": float(np.median([len(c) for c in cands.values()])),
                       "pool_size_p90": float(np.percentile([len(c) for c in cands.values()], 90)),
                       "rankers": {}}
            for rname in CFG["rankers"]:
                ranked = {}
                for k, c in cands.items():
                    if rname == "random":
                        key = lambda i: h(mkeys[i])
                    elif rname == "mass":
                        key = lambda i, m=est[k]: (abs(ppm(m, mmass[i])), h(mkeys[i]))
                    else:
                        key = lambda i, m=est[k]: (-mnlibs[i], -mnspec[i], abs(ppm(m, mmass[i])), h(mkeys[i]))
                    ranked[k] = [mkeys[i] for i in sorted(c.tolist(), key=key)]
                kr = key_ranks(ranked, {k: k for k in answers})
                summ = summarize(kr)
                if win == CFG["primary_ppm_window"]:
                    t1 = time.time()
                    off, off_ranks = official_mrr({k: [msmiles[x] for x in v[:25]] for k, v in ranked.items()}, answers)
                    summ["official_mrr@25"] = off
                    summ["official_scoring_seconds"] = round(time.time() - t1, 1)
                    disagree = [k for k in answers if (off_ranks[k] or 0) != ((kr[k] or 0) if (kr[k] or 99) <= 25 else 0)]
                    summ["n_key_vs_official_disagreements"] = len(disagree)
                    for k in answers:
                        specs = by_mol[k]
                        modes = sorted({s[2] for s in specs})
                        per_mol_rows.append({
                            "query_set": qname, "ranker": rname, "scoring_ik14": k,
                            "rank": kr[k] or "", "pool_size": len(cands[k]),
                            "n_spectra": len(specs), "adducts": "|".join(sorted({s[1] for s in specs})),
                            "mode": "+".join(modes), "mass": round(float(mmass[kidx[k]]), 4),
                            "mass_bin": mass_bin(float(mmass[kidx[k]])),
                            "est_ppm_error": round(ppm(est[k], float(mmass[kidx[k]])), 3),
                        })
                win_res["rankers"][rname] = summ
            set_res["windows"][str(win)] = win_res
        results["sets"][qname] = set_res
        print(f"[{time.time()-t0:6.1f}s] {qname}: "
              + json.dumps({r: round(v['mrr@25'], 4) for r, v in set_res['windows'][str(CFG['primary_ppm_window'])]['rankers'].items()}),
              flush=True)

    # adduct shift sanity: ppm error of neutral mass estimate vs labelled structure, per adduct
    with open(os.path.join(EXP_DIR, "adduct_mass_check.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["adduct", "n", "median_ppm", "median_abs_ppm", "p95_abs_ppm"])
        for ad, v in sorted(adduct_check.items()):
            v = np.array(v)
            w.writerow([ad, len(v), round(float(np.median(v)), 3), round(float(np.median(abs(v))), 3),
                        round(float(np.percentile(abs(v), 95)), 3)])

    with open(os.path.join(EXP_DIR, "per_molecule.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_mol_rows[0].keys()))
        w.writeheader()
        w.writerows(per_mol_rows)

    results["runtime_seconds"] = round(time.time() - t0, 1)
    results["peak_memory_mb"] = round(peak_memory_mb(), 1)
    results["versions"] = {"python": platform.python_version(), "rdkit": rdkit.__version__,
                           "pyarrow": pa.__version__, "numpy": np.__version__}
    results["inputs_manifest"] = {
        "reference_index": json.load(open("data/interim/reference_index_manifest.json"))["input"]["sha256"],
        "splits": json.load(open(f"data/processed/splits_{CFG['split_version']}/manifest.json"))["outputs"],
    }
    with open(os.path.join(EXP_DIR, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"done in {results['runtime_seconds']} s, peak {results['peak_memory_mb']} MB")


if __name__ == "__main__":
    main()
