"""exp10 audit (post hoc, written while run.py was running; does not change the pre-registered selection).

Recomputes every grid configuration from run.py's caches, independently of results.json, and reports:
  - integrity: caches, grid completeness, agreement with results.json;
  - regression: PubChem-off vs exp05 cached scores (per-candidate score differences, rank and prediction changes);
  - paired per-query comparison of each configuration with PubChem-off: MRR, coverage, difference, SE, 95% CI, n;
  - failure modes: pool size vs precision, NP-threshold losses, crowding-out of COCONUT/training candidates,
    subpopulations, concentration of the gain in a few molecules.
Run from the project root after run.py:  python experiments/exp10/audit.py
Writes experiments/exp10/audit.json and audit_per_config.csv.
"""

from __future__ import annotations

import csv
import json
import math
import os
import pickle
import sys

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
CFG = json.load(open(os.path.join(HERE, "config.json")))
CACHE = "data/processed/exp10"
SETS = ["e180_class1", "np_class1", "rare_np_class2", "np_class2", "pc_gap"]
LAM = 1.5


def rr(r):
    return 1.0 / r if r and r <= 25 else 0.0


def main() -> None:
    from casmi.pipeline2 import merge, score_external
    from casmi.splits import load_query_set

    out = {"integrity": {}, "regression": {}, "paired": {}, "failure_modes": {}}
    res = json.load(open(os.path.join(HERE, "results.json")))

    scored = {n: pickle.load(open(os.path.join(CACHE, f"scored_{n}.pkl"), "rb")) for n in SETS}
    answers = {n: load_query_set(n, CFG["split_version"]).answers for n in SETS}
    out["integrity"]["molecules"] = {n: [len(scored[n]), len(answers[n]), set(scored[n]) == set(answers[n])] for n in SETS}

    # ---- PubChem candidates and fingerprints (same subset run.py used) -----------------------------
    cand = pq.read_table(os.path.join(CACHE, "pubchem_candidates.parquet"))
    z = np.load(os.path.join(CACHE, "pubchem_fp.npz"))
    idx, fp = z["idx"], z["fp"]
    sub = cand.take(idx)
    e_mass = sub["mass"].to_numpy()
    out["integrity"]["pubchem"] = {
        "candidates_total": cand.num_rows, "distinct_fast_keys": len(set(cand["fast_ik14"].to_pylist())),
        "mass_sorted": bool(np.all(np.diff(cand["mass"].to_numpy()) >= 0)),
        "window_union": int(len(idx)), "fp_rows": int(fp.shape[0]), "zero_fps": int((fp.sum(axis=1) == 0).sum()),
        "np_min": float(np.min(cand["np_score"].to_numpy())), "results_json_window_union": res["inputs"]["pubchem_candidates_in_windows"]}
    del cand
    external = {n: score_external(scored[n], e_mass, sub["fast_ik14"].to_pylist(), sub["smiles"].to_pylist(), fp,
                                  sub["np_score"].to_numpy()) for n in SETS}

    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    extra = json.load(open(os.path.join(CACHE, "official_keys.json")))
    out["integrity"]["official_keys"] = {"n": len(extra), "null": sum(v is None for v in extra.values())}

    taus = [math.inf if t == "off" else float(t) for t in CFG["grid"]["tau"]]
    configs = [(t, mu) for t in taus for mu in (CFG["grid"]["mu"] if math.isfinite(t) else [1.0])]
    lab = lambda t, mu: "off" if not math.isfinite(t) else f"tau={t:g},mu={mu:g}"
    out["integrity"]["configs_expected"] = len(configs)
    out["integrity"]["configs_in_results_json"] = sorted(res["grid"])
    out["integrity"]["missing_in_results_json"] = [lab(*c) for c in configs if lab(*c) not in res["grid"]]

    ranks, tops = {}, {}
    for n in SETS:
        for c in configs:
            m = merge(scored[n], LAM, external=external[n], ext_mu=c[1], ext_tau=c[0])
            r = {}
            for mid, lst in m.items():
                pos = None
                for i, (kind, ident, smi) in enumerate(lst, 1):
                    key = ident if kind == "train" else key_cache.get(smi, extra.get(smi))
                    if key == mid:
                        pos = i
                        break
                r[mid] = pos
            ranks[(n, c)] = r
            tops[(n, c)] = m
    mism = []
    for n in SETS:
        for c in configs:
            a = sum(rr(v) for v in ranks[(n, c)].values()) / len(ranks[(n, c)])
            b = res["grid"][lab(*c)][n]["mrr@25"]
            if abs(a - b) > 1e-12:
                mism.append([n, lab(*c), a, b])
    out["integrity"]["recomputed_vs_results_json_mismatches"] = mism

    # ---- regression vs exp05 ---------------------------------------------------------------------------
    for n in ("e180_class1", "np_class1", "rare_np_class2", "np_class2"):
        old = pickle.load(open(f"data/processed/exp05_scored_{n}.pkl", "rb"))
        new = scored[n]
        d1 = d2 = 0.0
        cand_set_diff = 0
        for mid in old:
            o, w = old[mid], new[mid]
            if [x[0] for x in o["train"]] != [x[0] for x in w["train"]] or [x[0] for x in o["coconut"]] != [x[0] for x in w["coconut"]]:
                cand_set_diff += 1
                continue
            d1 = max(d1, max((abs(a[2] - b[2]) for a, b in zip(o["train"], w["train"])), default=0.0))
            d2 = max(d2, max((abs(a[2] - b[2]) for a, b in zip(o["coconut"], w["coconut"])), default=0.0))
        mo, mn = merge(old, LAM), merge(new, LAM)
        changed = sum(mo[k] != mn[k] for k in old)
        out["regression"][n] = {"n_old": len(old), "n_new": len(new), "same_molecules": set(old) == set(new),
                                "candidate_set_differences": cand_set_diff, "max_abs_diff_s1": d1, "max_abs_diff_s2": d2,
                                "changed_top25_predictions": changed,
                                "exp05_registry_mrr_lambda1.5": json.load(open("experiments/exp05/results.json"))["grid"]["1.5"][n]["mrr@25"],
                                "exp10_off_mrr": res["grid"]["off"][n]["mrr@25"]}
        del old

    # ---- paired comparisons ----------------------------------------------------------------------------
    off = (math.inf, 1.0)
    rows = []
    for n in SETS:
        base = ranks[(n, off)]
        mids = sorted(base)
        b = np.array([rr(base[k]) for k in mids])
        for c in configs:
            x = np.array([rr(ranks[(n, c)][k]) for k in mids])
            d = x - b
            se = float(d.std(ddof=1) / math.sqrt(len(d)))
            rows.append({"set": n, "config": lab(*c), "n": len(d), "mrr": round(float(x.mean()), 4),
                         "recall@25": round(float(np.mean([bool(ranks[(n, c)][k]) for k in mids])), 4),
                         "diff_vs_off": round(float(d.mean()), 4), "se": round(se, 4),
                         "ci95_lo": round(float(d.mean() - 1.96 * se), 4), "ci95_hi": round(float(d.mean() + 1.96 * se), 4),
                         "n_better": int((d > 0).sum()), "n_worse": int((d < 0).sum())})
    # overall objective (paired SE combining the three independent sets)
    for c in configs:
        g = {r["set"]: r for r in rows if r["config"] == lab(*c)}
        diff = 0.2 * g["e180_class1"]["diff_vs_off"] + 0.4 * g["rare_np_class2"]["diff_vs_off"] + 0.4 * g["pc_gap"]["diff_vs_off"]
        se = math.sqrt((0.2 * g["e180_class1"]["se"]) ** 2 + (0.4 * g["rare_np_class2"]["se"]) ** 2 + (0.4 * g["pc_gap"]["se"]) ** 2)
        rows.append({"set": "OBJECTIVE", "config": lab(*c), "n": sum(g[s]["n"] for s in ("e180_class1", "rare_np_class2", "pc_gap")),
                     "mrr": round(res["grid"][lab(*c)]["objective"], 4), "recall@25": "",
                     "diff_vs_off": round(diff, 4), "se": round(se, 4), "ci95_lo": round(diff - 1.96 * se, 4),
                     "ci95_hi": round(diff + 1.96 * se, 4), "n_better": "", "n_worse": ""})
    with open(os.path.join(HERE, "audit_per_config.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    out["paired"] = rows

    # ---- failure modes ---------------------------------------------------------------------------------
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    iks = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        iks.setdefault(k, set()).add(i)
    fm = {}
    # (a) coverage vs ranking on pc_gap: answer in the PubChem pool (fast key) at each tau, and MRR conditional on that
    for n in ("pc_gap", "rare_np_class2", "np_class1"):
        d = {}
        for t in taus:
            if not math.isfinite(t):
                continue
            inpool = {mid for mid, lst in external[n].items() if any(f in iks.get(mid, ()) and nps >= t for f, _, _, _, nps in lst)}
            for mu in CFG["grid"]["mu"]:
                r = ranks[(n, (t, mu))]
                d[lab(t, mu)] = {"answer_in_pubchem_pool": len(inpool),
                                 "mrr_given_in_pool": round(float(np.mean([rr(r[k]) for k in inpool])), 4) if inpool else None,
                                 "recall@25_given_in_pool": round(float(np.mean([bool(r[k]) for k in inpool])), 4) if inpool else None}
        fm[f"coverage_vs_ranking_{n}"] = d
    # answer's NP score in PubChem for pc_gap answers in the pool (what each tau removes)
    gap_np = []
    for mid, lst in external["pc_gap"].items():
        v = [nps for f, _, _, _, nps in lst if f in iks.get(mid, ())]
        if v:
            gap_np.append(max(v))
    fm["pc_gap_answer_np_in_pubchem"] = {"n_in_pool_at_-0.5": len(gap_np),
                                         "kept_at": {str(t): int(sum(v >= t for v in gap_np)) for t in taus if math.isfinite(t)}}
    # (b) pool size vs precision: for rare_np_class2 molecules ranked in the top 25 with PubChem off, how they fare by PubChem pool size
    for n in ("rare_np_class2", "np_class1", "pc_gap"):
        sizes = {mid: len(external[n][mid]) for mid in scored[n]}
        q = np.quantile(list(sizes.values()), [0.25, 0.5, 0.75])
        bins = lambda s: int(np.searchsorted(q, s, side="right"))
        tbl = {}
        for t, mu in configs:
            if not math.isfinite(t):
                continue
            per = {}
            for mid in scored[n]:
                bi = bins(sizes[mid])
                per.setdefault(bi, []).append(rr(ranks[(n, (t, mu))][mid]) - rr(ranks[(n, off)][mid]))
            tbl[lab(t, mu)] = {f"q{bi}": [len(v), round(float(np.mean(v)), 4)] for bi, v in sorted(per.items())}
        fm[f"pool_size_quartile_diff_{n}"] = {"quartile_edges_pubchem_pool_at_-0.5": [int(x) for x in q], "diff_by_quartile": tbl}
    # (c) crowding: mean number of training / COCONUT / PubChem entries in the top 25
    crowd = {}
    for n in ("rare_np_class2", "np_class1", "pc_gap"):
        crowd[n] = {}
        for c in configs:
            k = {"train": 0, "coconut": 0, "external": 0}
            for lst in tops[(n, c)].values():
                for kind, _, _ in lst:
                    k[kind] += 1
            crowd[n][lab(*c)] = {kk: round(v / len(tops[(n, c)]), 2) for kk, v in k.items()}
    fm["top25_composition"] = crowd
    # (d) subpopulations of pc_gap: library and NP bin
    libs = dict(zip(*[pq.read_table("data/interim/molecules.parquet", columns=[c])[c].to_pylist() for c in ("scoring_ik14", "libs")]))
    qm = load_query_set("pc_gap", CFG["split_version"]).molecules.to_pydict()
    npsc = dict(zip(qm["scoring_ik14"], qm["np_score"]))
    edges = json.load(open(f"data/processed/splits_{CFG['split_version']}/manifest.json"))["pc_gap_sampling"]["np_bin_edges_from_np_class1"]
    sel = res["selected"]
    best = next(c for c in configs if lab(*c) == sel)
    sp = {}
    for key, f in (("library", lambda m: libs[m][0]), ("np_bin", lambda m: int(np.searchsorted(edges, npsc[m], side="right")))):
        g = {}
        for mid in scored["pc_gap"]:
            g.setdefault(f(mid), []).append((rr(ranks[("pc_gap", best)][mid]), rr(ranks[("pc_gap", off)][mid])))
        sp[key] = {str(k): {"n": len(v), "mrr_selected": round(float(np.mean([a for a, _ in v])), 4),
                            "mrr_off": round(float(np.mean([b for _, b in v])), 4)} for k, v in sorted(g.items(), key=lambda x: str(x[0]))}
    fm["pc_gap_subpopulations_selected_config"] = sp
    # (e) concentration: share of the pc_gap gain from the top molecules; gain without the top 5
    d = sorted((rr(ranks[("pc_gap", best)][m]) - rr(ranks[("pc_gap", off)][m]) for m in scored["pc_gap"]), reverse=True)
    tot = sum(d)
    fm["pc_gap_gain_concentration"] = {"total_gain_sum": round(tot, 3), "n_positive": sum(x > 0 for x in d),
                                       "share_top5": round(sum(d[:5]) / tot, 3) if tot else None,
                                       "share_top10": round(sum(d[:10]) / tot, 3) if tot else None,
                                       "mean_gain_without_top5": round(sum(d[5:]) / len(d), 4),
                                       "mean_gain": round(tot / len(d), 4),
                                       "rank1_hits": sum(1 for m in scored["pc_gap"] if ranks[("pc_gap", best)][m] == 1)}
    out["failure_modes"] = fm

    # ---- independent selection + decision rule (pre-registered objective, recomputed from reconstructed ranks) --
    def mrr(n, c, keep=None):
        ks = [k for k in scored[n] if keep is None or keep(k)]
        return float(np.mean([rr(ranks[(n, c)][k]) for k in ks]))

    def objective(c, keep=None):
        return 0.2 * mrr("e180_class1", c, keep) + 0.8 * (0.5 * mrr("rare_np_class2", c, keep) + 0.5 * mrr("pc_gap", c, keep))

    best_ind = max(configs, key=objective)
    g = {r["set"]: r for r in rows if r["config"] == lab(*best_ind)}
    obj_row = next(r for r in rows if r["set"] == "OBJECTIVE" and r["config"] == lab(*best_ind))
    np1_cost = mrr("np_class1", off) - mrr("np_class1", best_ind)
    out["decision_independent"] = {
        "selected": lab(*best_ind), "same_as_run_py": lab(*best_ind) == res["selected"],
        "objective_gain": obj_row["diff_vs_off"], "objective_se": obj_row["se"],
        "criterion1_gain_gt_2se": obj_row["diff_vs_off"] > 2 * obj_row["se"],
        "np_class1_cost": round(np1_cost, 4), "criterion2_np1_cost_le_0.03": np1_cost <= 0.03,
        "run_py_decision": res["selected_vs_off"]}

    # ---- sensitivity analyses (not selection criteria) -------------------------------------------------
    rng = np.random.default_rng(CFG["seed"])
    sens = {}
    for n in SETS:
        mids = sorted(scored[n])
        d = np.array([rr(ranks[(n, best_ind)][k]) - rr(ranks[(n, off)][k]) for k in mids])
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        ds = np.sort(d)[::-1]
        sens[n] = {"n": len(d), "mean": round(float(d.mean()), 4), "median": float(np.median(d)),
                   "n_better": int((d > 0).sum()), "n_worse": int((d < 0).sum()), "n_tied": int((d == 0).sum()),
                   "quantiles_5_25_50_75_95": [round(float(x), 4) for x in np.percentile(d, [5, 25, 50, 75, 95])],
                   "bootstrap_ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
                   # leave-top-k-out: drop the k largest gains (or losses) and divide by the full n (conservative)
                   "mean_without_top_k_gains": {str(k): round(float(ds[k:].sum() / len(d)), 4) for k in (1, 5, 10, 25)},
                   "mean_without_top_k_losses": {str(k): round(float(ds[:-k].sum() / len(d)), 4) for k in (1, 5, 10, 25)}}
    # selection bias: choose on half A of each set (hash of key), evaluate the chosen config on half B
    import hashlib
    half = lambda k: int(hashlib.sha1(f"{CFG['seed']}:audit:{k}".encode()).hexdigest(), 16) % 2
    pick_a = max(configs, key=lambda c: objective(c, lambda k: half(k) == 0))
    gain_b = objective(pick_a, lambda k: half(k) == 1) - objective(off, lambda k: half(k) == 1)
    gain_b_best = objective(best_ind, lambda k: half(k) == 1) - objective(off, lambda k: half(k) == 1)
    from statistics import NormalDist
    z_bonf = NormalDist().inv_cdf(1 - 0.05 / (2 * (len(configs) - 1)))
    sens["selection_bias"] = {
        "n_configs_compared_to_off": len(configs) - 1,
        "split_half_selected_on_A": lab(*pick_a), "gain_on_B_for_A_pick": round(gain_b, 4),
        "gain_on_B_for_full_pick": round(gain_b_best, 4),
        "bonferroni_z_95_two_sided": round(z_bonf, 3),
        "full_pick_z": round(obj_row["diff_vs_off"] / obj_row["se"], 2) if obj_row["se"] else None}
    out["sensitivity"] = sens
    json.dump(out, open(os.path.join(HERE, "audit.json"), "w"), indent=1, default=str)
    print(json.dumps({k: out[k] for k in ("integrity", "regression", "decision_independent")}, indent=1, default=str))


if __name__ == "__main__":
    main()
