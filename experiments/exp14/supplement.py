"""exp14 supplementary analyses — POST HOC (requested after the pre-registration; run.py and its outputs are unchanged).

Uses exp14's caches and run.py's results.json / per_molecule.csv. Adds:
  H1  per-set query-spectrum descriptors (timsTOF share, peaks, spectral entropy of the query spectra), neighbour score
      distributions (top-1 / top-5 mean / top-10 mean) with Cliff's delta against np_class1 (timsTOF test-domain reference),
      neighbour diversity (distinct neighbour keys, mean pairwise Tanimoto among the top-10 neighbours = family concentration),
      and sub002 MRR by top-1 spectral-score tertile;
  H2  per-answer nearest training-structure Tanimoto and relative counts (masked reference), share with no relative >= 0.5,
      and MRR by structural-proximity bin for sub002 / sub003 / sub004;
  H3  leave-one-submission-out: refit the mixture on 3 of the 4 public scores (grid, same model and noise), predict the 4th;
  H4  observed LB deltas against the paired-noise SD from run.py.
Usage:  python experiments/exp14/supplement.py   -> experiments/exp14/supplement.json, supplement_per_molecule.csv
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import os
import pickle
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
CFG = json.load(open(os.path.join(HERE, "config.json")))
RES = json.load(open(os.path.join(HERE, "results.json")))
LB = CFG["observed_public_lb"]
SYS = ["sub001", "sub002", "sub003", "sub004"]


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.sort(np.asarray(b))
    lt = np.searchsorted(b, a, side="left")
    gt = len(b) - np.searchsorted(b, a, side="right")
    return float((lt.sum() - gt.sum()) / (len(a) * len(b)))


def q(x, qs=(10, 25, 50, 75, 90)):
    return [round(float(v), 3) for v in np.percentile(x, qs)]


def main():
    from casmi.pipeline2 import _POP, _fp_matrix
    from casmi.spectra import clean_spectrum
    from casmi.splits import load_query_set

    out = {"note": "post hoc; requested after pre-registration; does not change run.py's analysis"}
    SRC = {"np_class1": "data/processed/exp12/scored_np_class1.pkl", "e180_class1": "data/processed/exp12/scored_e180_class1.pkl",
           "np_class2": "data/processed/exp11/scored_np_class2.pkl", "rare_np_class2": "data/processed/exp11/scored_rare_np_class2.pkl",
           "pc_gap": "data/processed/exp11/scored_pc_gap.pkl"}
    scored, qsets = {}, {}
    for n, p in SRC.items():
        scored[n] = pickle.load(open(p, "rb"))
        qsets[n] = load_query_set(n, "v5")
    pops = {}
    for r in csv.DictReader(open("experiments/exp11/per_molecule.csv", encoding="utf-8")):
        pops.setdefault(r["population"], set()).add(r["scoring_ik14"])
    scored["C3"] = {k: v for k, v in scored["pc_gap"].items() if k in pops["C3"]}
    qsets["C3"] = qsets["pc_gap"]
    scored["local_test"] = pickle.load(open("data/processed/exp14/scored_local_test.pkl", "rb"))
    rrs = {}
    for r in csv.DictReader(open(os.path.join(HERE, "per_molecule.csv"), encoding="utf-8")):
        rrs[(r["set"], r["scoring_ik14"])] = {s: float(r[f"rr_{s}"]) for s in SYS}

    # ---- H1: query spectra and neighbour scores ---------------------------------------------------------------
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "is_timstof", "num_peaks"]).to_pydict()
    tims = dict(zip(sm["row_id"], sm["is_timstof"]))
    npk = dict(zip(sm["row_id"], sm["num_peaks"]))
    del sm
    need_rows = set()
    for n in ("np_class1", "e180_class1", "np_class2", "rare_np_class2", "pc_gap"):
        need_rows |= set(qsets[n].queries["row_id"].to_pylist())
    need = np.array(sorted(need_rows), dtype=np.int64)
    ent = {}
    pf = pq.ParquetFile("data/raw/train.parquet", memory_map=True, pre_buffer=False, buffer_size=8 << 20)
    start = 0
    for rg in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg).num_rows
        lo, hi = np.searchsorted(need, [start, start + n_rg])
        if hi > lo:
            t = pf.read_row_group(rg, columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]).take(pa.array(need[lo:hi] - start))
            for r, mz, it, pmz in zip(need[lo:hi].tolist(), t.column(0).to_pylist(), t.column(1).to_pylist(), t.column(2).to_pylist()):
                _, w = clean_spectrum(mz or [], it or [], pmz, min_rel_intensity=0.01, max_peaks=50, precursor_margin=1.6)
                p = np.asarray(w, float)
                p = p[p > 0] / p.sum() if p.sum() > 0 else np.array([1.0])
                ent[r] = float(-(p * np.log(p)).sum())
        start += n_rg
    test = pq.read_table("data/raw/test.parquet", columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]).to_pydict()
    test_ent, test_pk = [], []
    for mz, it, pmz in zip(test["ms2_mzs"], test["ms2_normalized_intensities"], test["precursor_mz"]):
        _, w = clean_spectrum(mz or [], it or [], pmz, min_rel_intensity=0.01, max_peaks=50, precursor_margin=1.6)
        p = np.asarray(w, float)
        p = p[p > 0] / p.sum() if p.sum() > 0 else np.array([1.0])
        test_ent.append(float(-(p * np.log(p)).sum()))
        test_pk.append(len(mz or []))

    def nbstats(sc):
        top1 = np.array([float(d["nb"][1][0]) if len(d["nb"][1]) else 0.0 for d in sc.values()])
        top5 = np.array([float(np.mean(d["nb"][1][:5])) if len(d["nb"][1]) else 0.0 for d in sc.values()])
        top10 = np.array([float(np.mean(d["nb"][1])) if len(d["nb"][1]) else 0.0 for d in sc.values()])
        conc, distinct = [], []
        for d in sc.values():
            f = d["nb"][0]
            if len(f) > 1:
                inter = _POP[np.bitwise_and(f[:, None, :], f[None, :, :])].sum(axis=2).astype(float)
                nb = _POP[f].sum(axis=1).astype(float)
                tm = inter / np.maximum(nb[:, None] + nb[None, :] - inter, 1)
                conc.append(float(tm[np.triu_indices(len(f), 1)].mean()))
            distinct.append(len({k for k, _ in d.get("nb_struct", [])}) if d.get("nb_struct") else len(f))
        return top1, top5, top10, np.array(conc), np.array(distinct)
    ref = nbstats(scored["np_class1"])
    h1 = {}
    for n in ("np_class1", "e180_class1", "np_class2", "rare_np_class2", "pc_gap", "C3", "local_test"):
        top1, top5, top10, conc, distinct = nbstats(scored[n])
        row = {"molecules": len(scored[n]), "top1_quantiles_10_25_50_75_90": q(top1), "top5_mean_median": round(float(np.median(top5)), 3),
               "top10_mean_median": round(float(np.median(top10)), 3), "cliffs_delta_top1_vs_np_class1": round(cliffs_delta(top1, ref[0]), 3),
               "cliffs_delta_top10_vs_np_class1": round(cliffs_delta(top10, ref[2]), 3),
               "neighbour_family_concentration_median": round(float(np.median(conc)), 3) if len(conc) else None,
               "cliffs_delta_concentration_vs_np_class1": round(cliffs_delta(conc, ref[3]), 3) if len(conc) else None}
        if n == "local_test":
            row.update({"timstof_share": 1.0, "query_peaks_median": float(np.median(test_pk)), "query_entropy_median": round(float(np.median(test_ent)), 3),
                        "note": "enveda-180 training examples (format reference only); their own spectra are in the reference"})
        else:
            rows = [r for r, k in zip(qsets[n].queries["row_id"].to_pylist(), qsets[n].queries["scoring_ik14"].to_pylist()) if k in scored[n]]
            row.update({"timstof_share": round(float(np.mean([bool(tims[r]) for r in rows])), 3),
                        "query_peaks_median": float(np.median([npk[r] for r in rows])),
                        "query_entropy_median": round(float(np.median([ent[r] for r in rows])), 3)})
            # sub002 MRR by top-1 tertile (tertile edges from this set)
            mids = list(scored[n])
            e = np.percentile(top1, [33.3, 66.7])
            b = np.searchsorted(e, top1, side="right")
            row["sub002_mrr_by_top1_tertile"] = [round(float(np.mean([rrs[(n, m)]["sub002"] for m, bb in zip(mids, b) if bb == t])), 3) for t in range(3)]
            row["top1_tertile_edges"] = [round(float(x), 3) for x in e]
        h1[n] = row
    out["H1"] = h1

    # ---- H2: per-answer structural proximity and MRR by bin ---------------------------------------------------
    smap = pq.read_table("data/processed/submission_bundle_v2/structure_map.parquet", columns=["normalized_smiles", "scoring_ik14", "fp"])
    s_key = smap["scoring_ik14"].to_pylist()
    s_smi = smap["normalized_smiles"].to_pylist()
    fp = _fp_matrix(smap["fp"])
    nbits = _POP[fp].sum(axis=1).astype(np.float64)
    first, smi_idx = {}, {s: i for i, s in enumerate(s_smi)}
    for i, k in enumerate(s_key):
        first.setdefault(k, i)
    key_arr = np.array(s_key, dtype=object)
    cache = "data/processed/exp14/proximity.pkl"
    prox = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    sets2 = {"np_class1": "np_class1", "e180_class1": "e180_class1", "np_class2": "np_class2", "rare_np_class2": "rare_np_class2",
             "pc_gap": "pc_gap"}
    for n, base in sets2.items():
        excl = qsets[base].excluded_molecules
        mask = np.array([k in excl for k in s_key]) if excl else np.zeros(len(s_key), bool)
        for mid, smi in qsets[base].answers.items():
            if (n, mid) in prox:
                continue
            i = smi_idx.get(smi, first.get(mid))
            a = fp[i]
            inter = _POP[np.bitwise_and(fp, a)].sum(axis=1).astype(np.float64)
            t = inter / np.maximum(nbits + float(_POP[a].sum()) - inter, 1)
            ok = (key_arr != mid) & ~mask
            tk, ks = t[ok], key_arr[ok]
            prox[(n, mid)] = (float(tk.max()), len(set(ks[tk >= 0.7])), len(set(ks[tk >= 0.5])))
        pickle.dump(prox, open(cache, "wb"))
    for mid in scored["np_class2"]:
        prox[("np_class3", mid)] = prox[("np_class2", mid)]
    for mid in scored["C3"]:
        prox[("C3", mid)] = prox[("pc_gap", mid)]
    h2 = {}
    bins = [(0, 0.5), (0.5, 0.7), (0.7, 1.01)]
    for n in ("np_class1", "e180_class1", "np_class2", "np_class3", "rare_np_class2", "C3"):
        mids = [m for (s, m) in prox if s == n]
        mx = np.array([prox[(n, m)][0] for m in mids])
        row = {"n": len(mids), "nearest_tanimoto_quantiles_10_25_50_75_90": q(mx),
               "share_no_relative_ge_0.5": round(float(np.mean(mx < 0.5)), 3), "share_relative_ge_0.7": round(float(np.mean(mx >= 0.7)), 3),
               "relatives_ge_0.7_median": float(np.median([prox[(n, m)][1] for m in mids])),
               "cliffs_delta_nearest_vs_np_class1": round(cliffs_delta(mx, np.array([prox[("np_class1", m)][0] for (s, m) in prox if s == "np_class1"])), 3),
               "mrr_by_nearest_tanimoto_bin": {}}
        for lo, hi in bins:
            sel = [m for m, v in zip(mids, mx) if lo <= v < hi]
            row["mrr_by_nearest_tanimoto_bin"][f"[{lo},{min(hi, 1.0)})"] = {"n": len(sel), **{s: round(float(np.mean([rrs[(n, m)][s] for m in sel])), 3) if sel else None
                                                                                       for s in ("sub002", "sub003", "sub004")}}
        h2[n] = row
    out["H2"] = h2
    with open(os.path.join(HERE, "supplement_per_molecule.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "scoring_ik14", "nearest_tanimoto", "relatives_ge_0.7", "relatives_ge_0.5"])
        for (n, m), v in sorted(prox.items()):
            w.writerow([n, m, round(v[0], 4), v[1], v[2]])

    # ---- H3: leave-one-submission-out ----------------------------------------------------------------------
    mrr = RES["mrr_by_set_and_system"]
    pmap = {"pc_gap_in_pubchem (exp11 C2p)": "C2p", "np_class3_with_pubchem": "np_class3"}
    cls = CFG["part_C_mixture"]["classes"]
    grid = np.arange(0, 1.0001, 0.02)
    G = np.array([c for c in itertools.product(grid, repeat=4) if sum(c) <= 1 + 1e-9])
    loo = []
    for p1, p2c, p2p, p3 in itertools.product(cls["class1"], cls["class2_coconut"], cls["class2_pubchem_only"], cls["class3"]):
        sets4 = [p1, p2c, pmap.get(p2p, p2p), p3]
        A = np.array([[mrr[s4][s] for s4 in sets4] for s in SYS])
        pred = G @ A.T
        lb = np.array([LB[s] for s in SYS])
        for h in range(4):
            fit = [j for j in range(4) if j != h]
            err = ((pred[:, fit] - lb[fit]) ** 2).sum(axis=1)
            ok = err <= np.min(err) + 3 * 0.01 ** 2  # near-optimal set (within 0.01 rms per fitted point)
            ph = pred[ok, h]
            loo.append({"proxies": sets4, "held_out": SYS[h], "observed": lb[h], "prediction_range": [round(float(ph.min()), 4), round(float(ph.max()), 4)],
                        "best_prediction": round(float(pred[np.argmin(err), h]), 4), "n_near_optimal": int(ok.sum())})
    out["H3_leave_one_submission_out"] = loo

    # ---- H4: observed deltas vs paired noise -------------------------------------------------------------------
    noise = RES["paired_noise_sd_of_delta"]
    out["H4"] = {s: {"observed_delta_vs_sub002": round(LB[s] - LB["sub002"], 4),
                     **{f"z_n{n}": round((LB[s] - LB["sub002"]) / noise[f"{s} n_public={n}"], 2) for n in (100, 150, 200)}}
                 for s in ("sub003", "sub004")}
    json.dump(out, open(os.path.join(HERE, "supplement.json"), "w"), indent=2, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "H3_leave_one_submission_out"}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
