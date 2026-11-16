"""exp04: class-2 ranking of COCONUT candidates by analog transfer. See config.json (pre-registered).

Run from the project root:
  python experiments/exp04/run.py                 full run
  python experiments/exp04/run.py --limit 20      smoke test (writes to smoke/)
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
from bisect import bisect_left, bisect_right
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

TRAIN = "data/raw/train.parquet"
KEY_CACHE = "data/interim/coconut_scoring_keys.parquet"
# The runner is shared: `python experiments/exp04/run.py [EXP_DIR]` reads EXP_DIR/config.json and writes there.
_dir_args = [a for a in sys.argv[1:] if not a.startswith("-") and os.path.isdir(a)]
EXP_DIR = os.path.abspath(_dir_args[0]) if _dir_args else HERE
CFG = json.load(open(os.path.join(EXP_DIR, "config.json")))
SEED = CFG["seed"]


def _canon(smiles: str):
    from casmi.identity import canonicalize_smiles_to_ik14

    return smiles, canonicalize_smiles_to_ik14(smiles)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir", nargs="?", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    out_dir = EXP_DIR if args.limit is None else os.path.join(EXP_DIR, "smoke")
    os.makedirs(out_dir, exist_ok=True)

    import rdkit
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    from casmi.adducts import ADDUCT_SHIFT
    from casmi.candidates import molecule_neutral_masses, stable_hash
    from casmi.evaluation import key_ranks, official_mrr, peak_memory_mb, summarize
    from casmi.fragindex import FragmentIndex
    from casmi.spectra import clean_spectrum, entropy_weight
    from casmi.splits import load_query_set

    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    ns = CFG["neighbour_search"]

    # ---- query set, reference selection --------------------------------------------------------
    qs = load_query_set(CFG["query_sets"][0], CFG["split_version"])
    answers = qs.answers
    mols_q = sorted(answers)[: args.limit] if args.limit else sorted(answers)
    answers = {k: answers[k] for k in mols_q}

    sp = pq.read_table("data/interim/spectra_meta.parquet",
                       columns=["row_id", "scoring_ik14", "precursor_mz", "adduct", "ionization_mode",
                                "precursor_error_ppm"],
                       read_dictionary=["scoring_ik14", "adduct", "ionization_mode"]).unify_dictionaries().combine_chunks()
    qrows = sp.filter(pc.is_in(sp["row_id"], qs.queries["row_id"]))
    est = molecule_neutral_masses(qrows)
    qspec = {}
    for k, r, md in zip(qrows["scoring_ik14"].to_pylist(), qrows["row_id"].to_pylist(), qrows["ionization_mode"].to_pylist()):
        if k in answers:
            qspec.setdefault(k, []).append((r, md))

    mask = qs.reference_mask(sp["row_id"], sp["scoring_ik14"])
    err = sp["precursor_error_ppm"].to_numpy(zero_copy_only=False)
    mask &= np.isnan(err) | (np.abs(err) <= 20)
    ref = sp.filter(pa.array(mask)).select(["row_id", "scoring_ik14", "adduct", "ionization_mode"])
    del sp, err, mask
    gc.collect()
    test_adducts = set(ADDUCT_SHIFT)
    buckets: dict[tuple[str, str], list] = {}
    for r, k, ad, md in zip(ref["row_id"].to_pylist(), ref["scoring_ik14"].to_pylist(), ref["adduct"].to_pylist(),
                            ref["ionization_mode"].to_pylist()):
        buckets.setdefault((k, md), []).append((ad not in test_adducts, stable_hash(str(r), SEED), r))
    del ref
    sel = []  # (row_id, molecule key, mode)
    for (k, md), v in buckets.items():
        for *_, r in sorted(v)[: ns["per_molecule_mode"] if isinstance(ns["per_molecule_mode"], int) else 2]:
            sel.append((r, k, md))
    del buckets
    gc.collect()
    sel.sort()
    log(f"{len(answers)} query molecules; {len(sel):,} reference spectra selected for the neighbour index")

    # ---- stream peaks ------------------------------------------------------------------------
    need_q = sorted(r for v in qspec.values() for r, _ in v)
    need = np.array(sorted(set([r for r, _, _ in sel]) | set(need_q)), dtype=np.int64)
    qset = set(need_q)
    peaks: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    pf = pq.ParquetFile(TRAIN, memory_map=True, pre_buffer=False, buffer_size=8 << 20)
    start = 0
    for rg in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg).num_rows
        lo, hi = np.searchsorted(need, [start, start + n_rg])
        pos = start
        start += n_rg
        if hi == lo:
            continue
        for batch in pf.iter_batches(batch_size=4096, row_groups=[rg],
                                     columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]):
            a, b = np.searchsorted(need, [pos, pos + batch.num_rows])
            if b > a:
                sub = batch.take(pa.array(need[a:b] - pos))
                for r, mzs, its, pmz in zip(need[a:b].tolist(), sub.column(0).to_pylist(), sub.column(1).to_pylist(),
                                            sub.column(2).to_pylist()):
                    mz, it = clean_spectrum(mzs or [], its or [], pmz, max_peaks=50 if r in qset else 20)
                    peaks[r] = (mz, entropy_weight(it).astype(np.float32))
            pos += batch.num_rows
    log(f"loaded {len(peaks):,} curated spectra")

    # ---- per-mode fragment indexes (query molecules' own spectra are excluded by the reference rule) ----
    mol_keys = sorted({k for _, k, _ in sel})
    mol_idx = {k: i for i, k in enumerate(mol_keys)}
    index = {}
    for md in ("positive", "negative"):
        rows_md = [(r, k) for r, k, m in sel if m == md]
        index[md] = FragmentIndex([peaks[r] for r, _ in rows_md], np.array([mol_idx[k] for _, k in rows_md], np.int64))
        log(f"index {md}: {index[md].n:,} spectra, {index[md].nbytes()/2**20:.0f} MB")
    for r, _, _ in sel:
        if r not in qset:
            peaks.pop(r, None)
    del sel
    gc.collect()

    # ---- neighbours ----------------------------------------------------------------------------
    k_nb = ns["k"]
    neighbours: dict[str, list[tuple[str, float]]] = {}
    for qk in answers:
        total = np.zeros(len(mol_keys), dtype=np.float64)
        for r, md in qspec[qk]:
            s = index[md].search(*peaks[r], tol=0.01)
            best = np.zeros(len(mol_keys), dtype=np.float32)
            nz = np.flatnonzero(s)
            np.maximum.at(best, index[md].owner[nz], s[nz])
            total += best
        total /= len(qspec[qk])
        top = np.argpartition(-total, k_nb)[:k_nb]
        top = top[np.argsort(-total[top])]
        neighbours[qk] = [(mol_keys[i], float(total[i])) for i in top]
    del index
    gc.collect()
    log("neighbour search done")

    # ---- COCONUT candidates ------------------------------------------------------------------
    coco = pq.read_table("data/interim/coconut_structures.parquet",
                         columns=["smiles", "fast_ik14", "exact_mass", "heavy_atom_composition"])
    coco = coco.filter(pc.is_valid(coco["fast_ik14"]))
    prior = Counter(coco["fast_ik14"].to_pylist())
    order = np.argsort(coco["exact_mass"].to_numpy(), kind="stable")
    c_mass = coco["exact_mass"].to_numpy()[order].tolist()
    c_smiles = pc.take(coco["smiles"], pa.array(order)).to_pylist()
    c_fast = pc.take(coco["fast_ik14"], pa.array(order)).to_pylist()
    c_hac = pc.take(coco["heavy_atom_composition"], pa.array(order)).to_pylist()
    del coco
    kc = pq.read_table(KEY_CACHE)
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    # official keys for same-composition candidates that the cache doesn't have yet (needed to locate the answer)
    from casmi.identity import heavy_atom_composition

    missing = set()
    for qk, smi in answers.items():
        hac = ";".join(f"{e}{n}" for e, n in heavy_atom_composition(smi))
        m = est[qk]
        for i in range(bisect_left(c_mass, m * (1 - 10e-6)), bisect_right(c_mass, m * (1 + 10e-6))):
            if c_hac[i] == hac and c_smiles[i] not in key_cache:
                missing.add(c_smiles[i])
    if missing:
        log(f"canonicalizing {len(missing):,} same-composition candidates missing from the key cache")
        with Pool(4) as pool:
            for s, k in pool.imap_unordered(_canon, sorted(missing), chunksize=16):
                key_cache[s] = k
        pq.write_table(pa.table({"smiles": list(key_cache), "scoring_ik14": list(key_cache.values())}), KEY_CACHE,
                       compression="zstd")
        log("key cache updated")
    mt = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles"])
    rep = dict(zip(mt["scoring_ik14"].to_pylist(), mt["rep_smiles"].to_pylist()))
    del mt

    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache = {}

    def fp(smi):
        if smi not in fp_cache:
            m = Chem.MolFromSmiles(smi)
            fp_cache[smi] = fpgen.GetFingerprint(m) if m is not None else None
        return fp_cache[smi]

    w = CFG["candidates"]
    ranked = {r: {} for r in CFG["rankers"]}
    diag = {}
    for qk in answers:
        m = est[qk]
        a, b = bisect_left(c_mass, m * (1 - 10e-6)), bisect_right(c_mass, m * (1 + 10e-6))
        seen, cands = set(), []
        for i in range(a, b):
            if c_fast[i] not in seen:
                seen.add(c_fast[i])
                cands.append(i)
        nb = [(rep[k], s) for k, s in neighbours[qk]]
        nb_fps = [fp(smi) for smi, _ in nb]
        sims = {}
        for i in cands:
            f = fp(c_smiles[i])
            sims[i] = DataStructs.BulkTanimotoSimilarity(f, nb_fps) if f is not None else [0.0] * len(nb_fps)
        s_w = np.array([s for _, s in nb])
        tb = lambda i: (-prior[c_fast[i]], abs(c_mass[i] - m) / m, stable_hash(c_fast[i], SEED))
        score = {
            "random": {i: 0.0 for i in cands},
            "mass": {i: 0.0 for i in cands},
            "coconut_prior": {i: 0.0 for i in cands},
            "analog_top1": {i: sims[i][0] for i in cands},
            "analog_max": {i: float(np.max(s_w * np.array(sims[i]))) for i in cands},
            "analog_wmean": {i: float(np.dot(s_w, sims[i]) / max(s_w.sum(), 1e-9)) for i in cands},
        }
        for r in CFG["rankers"]:
            if r == "random":
                key = lambda i: stable_hash(c_fast[i], SEED)
            elif r == "mass":
                key = lambda i: (abs(c_mass[i] - m) / m, stable_hash(c_fast[i], SEED))
            elif r == "coconut_prior":
                key = tb
            else:
                key = lambda i, r=r: (-score[r][i], *tb(i))
            ranked[r][qk] = sorted(cands, key=key)
        ans_pos = next((i for i in cands if key_cache.get(c_smiles[i]) == qk), None)
        ans_fp = fp(answers[qk])
        diag[qk] = {"pool": len(cands), "answer_in_pool": ans_pos is not None,
                    "top1_nb_score": round(nb[0][1], 4),
                    "answer_tanimoto_top1_nb": round(DataStructs.TanimotoSimilarity(ans_fp, nb_fps[0]), 4),
                    "answer_tanimoto_best_nb": round(max(DataStructs.BulkTanimotoSimilarity(ans_fp, nb_fps)), 4),
                    "_ans": ans_pos}

    # ---- evaluate -----------------------------------------------------------------------------
    results = {"config": CFG, "limit": args.limit, "rankers": {}}
    per_rank = {}
    for r in CFG["rankers"]:
        kr = {}
        for qk in answers:
            lst = ranked[r][qk]
            pos = diag[qk]["_ans"]
            kr[qk] = (lst.index(pos) + 1) if pos is not None else None
        per_rank[r] = kr
        results["rankers"][r] = summarize(kr)
    best_r = max((r for r in CFG["rankers"] if r.startswith("analog")), key=lambda r: results["rankers"][r]["mrr@25"])
    results["best_analog_ranker"] = best_r
    if args.limit is None:
        for r in (best_r, "coconut_prior"):
            t1 = time.time()
            off, off_ranks = official_mrr({qk: [c_smiles[i] for i in ranked[r][qk][:25]] for qk in answers}, answers)
            results["rankers"][r]["official_mrr@25"] = off
            results["rankers"][r]["official_seconds"] = round(time.time() - t1, 1)
            results["rankers"][r]["n_key_vs_official_disagreements"] = sum(
                1 for qk in answers if (off_ranks[qk] or 0) != ((per_rank[r][qk] or 0) if (per_rank[r][qk] or 99) <= 25 else 0))
    log(json.dumps({r: round(v["mrr@25"], 4) for r, v in results["rankers"].items()}))

    rows = []
    for qk in answers:
        d = {k: v for k, v in diag[qk].items() if not k.startswith("_")}
        rows.append({"scoring_ik14": qk, "n_query_spectra": len(qspec[qk]),
                     "modes": "+".join(sorted({md for _, md in qspec[qk]})), **d,
                     **{f"rank_{r}": per_rank[r][qk] or "" for r in CFG["rankers"]}})
    with open(os.path.join(out_dir, "per_molecule.csv"), "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)
    results["runtime_seconds"] = round(time.time() - t0, 1)
    results["peak_memory_mb"] = round(peak_memory_mb(), 1)
    results["versions"] = {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__}
    results["inputs"] = {"coconut_sha256": json.load(open("data/interim/coconut_manifest.json"))["input"]["sha256"],
                         "splits": json.load(open(f"data/processed/splits_{CFG['split_version']}/manifest.json"))["outputs"]}
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    log("done")


if __name__ == "__main__":
    main()
