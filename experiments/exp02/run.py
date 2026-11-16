"""exp02: spectral nearest-neighbour reranking of mass-window candidates. See config.json (pre-registered).

Run from the project root:
  python experiments/exp02/run.py                 full run
  python experiments/exp02/run.py --limit 30      smoke test (first 30 molecules per set; writes to smoke/)
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

import rdkit  # noqa: E402

from casmi.adducts import ADDUCT_SHIFT  # noqa: E402
from casmi.candidates import CandidateIndex, molecule_neutral_masses, stable_hash  # noqa: E402
from casmi.evaluation import key_ranks, official_mrr, peak_memory_mb, summarize  # noqa: E402
from casmi.spectra import clean_spectrum, cosine, entropy_similarity, entropy_weight  # noqa: E402
from casmi.splits import load_query_set  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "config.json")))
SEED = CFG["seed"]
TRAIN = "data/raw/train.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    out_dir = HERE if args.limit is None else os.path.join(HERE, "smoke")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time()-t0:7.1f}s] {msg}  (peak {peak_memory_mb():.0f} MB)", flush=True)

    sp = pq.read_table("data/interim/spectra_meta.parquet",
                       columns=["row_id", "scoring_ik14", "precursor_mz", "adduct", "ionization_mode",
                                "ingest_lib", "precursor_error_ppm"],
                       read_dictionary=["scoring_ik14", "adduct", "ionization_mode", "ingest_lib"]
                       ).unify_dictionaries().combine_chunks()
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles", "rep_exact_mass"])
    rc = CFG["reference_spectra"]
    test_adducts = set(ADDUCT_SHIFT)
    window = CFG["candidates"]["ppm_window"]

    # ---- phase A: candidates, query spectra, reference selection ---------------------------------
    plans = {}
    for name in CFG["query_sets"]:
        qs = load_query_set(name, CFG["split_version"])
        ci = CandidateIndex(qs, sp, mol)
        qrows = sp.filter(pc.is_in(sp["row_id"], qs.queries["row_id"]))
        est = molecule_neutral_masses(qrows)
        answers = qs.answers
        mols = sorted(answers)[: args.limit] if args.limit else sorted(answers)
        answers = {k: answers[k] for k in mols}
        qspec: dict[str, list[tuple[int, str]]] = {}
        for k, r, mode in zip(qrows["scoring_ik14"].to_pylist(), qrows["row_id"].to_pylist(),
                              qrows["ionization_mode"].to_pylist()):
            if k in answers:
                qspec.setdefault(k, []).append((r, mode))
        cands = {k: ci.window(est[k], window) for k in answers}
        need_modes: dict[str, set[str]] = {}
        for k, cs in cands.items():
            modes = {m for _, m in qspec[k]}
            for c in cs:
                need_modes.setdefault(c, set()).update(modes)

        ref = ci.ref.filter(pc.is_in(ci.ref["scoring_ik14"], pa.array(sorted(need_modes), pa.string())))
        err = ref["precursor_error_ppm"].to_numpy(zero_copy_only=False)
        ok = np.isnan(err) | (np.abs(err) <= 20)
        ref = ref.filter(pa.array(ok))
        buckets: dict[tuple[str, str], list] = {}
        for r, k, mode, ad in zip(ref["row_id"].to_pylist(), ref["scoring_ik14"].to_pylist(),
                                  ref["ionization_mode"].to_pylist(), ref["adduct"].to_pylist()):
            if mode in need_modes[k]:
                buckets.setdefault((k, mode), []).append((ad not in test_adducts, stable_hash(str(r), SEED), r))
        sel = {key: [r for *_, r in sorted(v)[: rc["max_per_candidate_per_mode"]]] for key, v in buckets.items()}
        plans[name] = dict(ci=ci, est=est, answers=answers, qspec=qspec, cands=cands, sel=sel)
        log(f"{name}: {len(answers)} molecules, {sum(len(c) for c in cands.values())} candidate slots, "
            f"{len(need_modes)} distinct candidates, {sum(len(v) for v in sel.values())} reference spectra selected")

    # ---- phase B: one streaming pass over train.parquet for the needed peak lists ---------------
    needed = set()
    for p in plans.values():
        for v in p["qspec"].values():
            needed.update(r for r, _ in v)
        for v in p["sel"].values():
            needed.update(v)
    needed_arr = np.array(sorted(needed), dtype=np.int64)
    log(f"loading {len(needed_arr):,} spectra")
    lib_of = dict(zip(needed_arr.tolist(), pc.take(sp["ingest_lib"], pa.array(needed_arr)).to_pylist()))
    # free the large metadata tables before touching the peak arrays (this machine has ~1-2 GB free)
    for p in plans.values():
        p["ci"].ref = None
    del sp, mol
    gc.collect()
    peaks: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    # buffered, non-prebuffered reads so a whole row-group column chunk is never held in memory
    pf = pq.ParquetFile(TRAIN, memory_map=True, pre_buffer=False, buffer_size=8 << 20)
    cc = CFG["peak_curation"]
    rg_start = 0
    for rg in range(pf.num_row_groups):
        rg_rows = pf.metadata.row_group(rg).num_rows
        lo, hi = np.searchsorted(needed_arr, [rg_start, rg_start + rg_rows])
        cur = rg_start
        rg_start += rg_rows
        if hi == lo:
            continue
        for batch in pf.iter_batches(batch_size=4096, row_groups=[rg],
                                     columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]):
            n = batch.num_rows
            a, b = np.searchsorted(needed_arr, [cur, cur + n])
            if b > a:
                sub = batch.take(pa.array(needed_arr[a:b] - cur))
                for rid, mzs, its, pmz in zip(needed_arr[a:b].tolist(), sub.column(0).to_pylist(),
                                              sub.column(1).to_pylist(), sub.column(2).to_pylist()):
                    mz, it = clean_spectrum(mzs or [], its or [], pmz, min_rel_intensity=cc["min_rel_intensity"],
                                            max_peaks=cc["max_peaks"], precursor_margin=cc["precursor_margin_da"])
                    peaks[rid] = (mz, it, entropy_weight(it))
            cur += n
            del batch
    log(f"loaded and curated {len(peaks):,} spectra")

    # ---- phase C: score -------------------------------------------------------------------------
    tol = CFG["similarity"]["fragment_tolerance_da"]
    results = {"config": CFG, "limit": args.limit, "sets": {}}
    per_mol = []
    for name, p in plans.items():
        ci, est, answers, qspec, cands, sel = p["ci"], p["est"], p["answers"], p["qspec"], p["cands"], p["sel"]
        n_pairs = 0
        scores: dict[str, dict[str, dict[str, float]]] = {}
        best_lib: dict[str, str] = {}
        for k in answers:
            per_c = {}
            for c in cands[k]:
                cos_q, ent_q, lib_best, ent_best = [], [], None, -1.0
                for qr, mode in qspec[k]:
                    qmz, qit, qw = peaks[qr]
                    bc, be = 0.0, 0.0
                    for rr in sel.get((c, mode), ()):
                        rmz, rit, rw = peaks[rr]
                        n_pairs += 1
                        sc = cosine(qmz, qit, rmz, rit, tol)
                        se = entropy_similarity(qmz, qw, rmz, rw, tol)
                        bc = max(bc, sc)
                        if se > be:
                            be = se
                        if se > ent_best:
                            ent_best, lib_best = se, lib_of[rr]
                    cos_q.append(bc)
                    ent_q.append(be)
                per_c[c] = {"cos_meanmax": float(np.mean(cos_q)), "ent_meanmax": float(np.mean(ent_q)),
                            "ent_max": float(np.max(ent_q))}
                if c == k:
                    best_lib[k] = lib_best or ""
            scores[k] = per_c
        log(f"{name}: scored {n_pairs:,} spectrum pairs")

        def tb(k, c):
            return (abs(ci.ppm_to(est[k], c)), stable_hash(c, SEED))

        ranked: dict[str, dict[str, list[str]]] = {r: {} for r in CFG["rankers"]}
        for k in answers:
            cs = cands[k]
            ranked["mass"][k] = sorted(cs, key=lambda c: tb(k, c))
            ranked["popularity"][k] = sorted(cs, key=lambda c: (-ci.popularity_key(c)[0], -ci.popularity_key(c)[1], *tb(k, c)))
            for r in ("cos_meanmax", "ent_meanmax", "ent_max"):
                ranked[r][k] = sorted(cs, key=lambda c, r=r: (-scores[k][c][r], *tb(k, c)))
            re = {c: i + 1 for i, c in enumerate(ranked["ent_meanmax"][k])}
            rp = {c: i + 1 for i, c in enumerate(ranked["popularity"][k])}
            ranked["ent_rrf_pop"][k] = sorted(cs, key=lambda c: (-(1 / (60 + re[c]) + 1 / (60 + rp[c])), *tb(k, c)))

        set_res = {"n_molecules": len(answers), "n_spectrum_pairs": n_pairs,
                   "pool_size_median": float(np.median([len(c) for c in cands.values()])), "rankers": {}}
        all_ranks = {}
        for r in CFG["rankers"]:
            kr = key_ranks(ranked[r], {k: k for k in answers})
            all_ranks[r] = kr
            summ = summarize(kr)
            if r in ("ent_meanmax", "ent_rrf_pop") and args.limit is None:
                off, off_ranks = official_mrr({k: [ci.smiles[c] for c in v[:25]] for k, v in ranked[r].items()}, answers)
                summ["official_mrr@25"] = off
                summ["n_key_vs_official_disagreements"] = sum(
                    1 for k in answers if (off_ranks[k] or 0) != ((kr[k] or 0) if (kr[k] or 99) <= 25 else 0))
            set_res["rankers"][r] = summ
        results["sets"][name] = set_res
        log(f"{name}: " + json.dumps({r: round(v['mrr@25'], 4) for r, v in set_res['rankers'].items()}))

        for k in answers:
            modes = sorted({m for _, m in qspec[k]})
            top = ranked["ent_meanmax"][k][0] if cands[k] else ""
            row = {"query_set": name, "scoring_ik14": k, "pool_size": len(cands[k]), "n_query_spectra": len(qspec[k]),
                   "mode": "+".join(modes), "mass": round(ci.mass[k], 4),
                   "answer_ref_spectra": sum(len(sel.get((k, m), ())) for m in modes),
                   "answer_ent_meanmax": round(scores[k].get(k, {}).get("ent_meanmax", float("nan")), 4),
                   "top1_ent_meanmax": round(scores[k][top]["ent_meanmax"], 4) if top else "",
                   "answer_best_ref_lib": best_lib.get(k, ""),
                   "answer_n_ref_libs": ci.n_ref_libs.get(k, 0)}
            for r in CFG["rankers"]:
                row[f"rank_{r}"] = all_ranks[r][k] or ""
            per_mol.append(row)

    with open(os.path.join(out_dir, "per_molecule.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_mol[0].keys()))
        w.writeheader()
        w.writerows(per_mol)
    results["runtime_seconds"] = round(time.time() - t0, 1)
    results["peak_memory_mb"] = round(peak_memory_mb(), 1)
    results["versions"] = {"python": platform.python_version(), "rdkit": rdkit.__version__,
                           "pyarrow": pa.__version__, "numpy": np.__version__}
    results["inputs_manifest"] = {
        "train_sha256": json.load(open("data/interim/reference_index_manifest.json"))["input"]["sha256"],
        "splits": json.load(open(f"data/processed/splits_{CFG['split_version']}/manifest.json"))["outputs"],
    }
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    log("done")


if __name__ == "__main__":
    main()
