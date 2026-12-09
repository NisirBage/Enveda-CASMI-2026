"""exp33: PubChem documentation prior on sub010's order (score = z(sub010) + 0.15 x pop). See config.json.

  .venv/Scripts/python experiments/exp33/run.py --stage pop    -> data/processed/exp33/pop_by_key.pkl, pop_summary.json
  .venv/Scripts/python experiments/exp33/run.py --stage eval   -> results.json, per_molecule.csv (once)
Reads exp29's and exp32's feature caches, scored sets and models read-only (sha-checked).
"""
from __future__ import annotations

import argparse, csv, hashlib, importlib.util, json, math, os, pickle, sys, time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


e25 = _load("e25", os.path.join(ROOT, "experiments", "exp25", "run.py"))
e29 = _load("e29", os.path.join(ROOT, "experiments", "exp29", "run.py"))
e32 = _load("e32", os.path.join(ROOT, "experiments", "exp32", "run.py"))
CFG = json.load(open(os.path.join(HERE, "config.json")))
W = 0.15
W_GRID = [0.05, 0.10, 0.25, 0.50]
ZB = 3.0
POPCSV = "data/external/pubchem_popularity/pool_popularity.csv"
CACHE = "data/processed/exp33"
E10 = ["E10_P050", "E10_P070", "E10_np05"]
E11 = ["E11_P050", "E11_P070", "E11_np05"]
C1 = ["E9", "np_class1", "e180_class1"]
sha = e29.sha
rr = e25.rr
zs = e32.zs


def _comp(smi):
    from casmi.identity import heavy_atom_composition
    try:
        return heavy_atom_composition(smi)
    except Exception:
        return None


def _official(smi):
    from casmi.identity import canonicalize_smiles_to_ik14
    try:
        return canonicalize_smiles_to_ik14(smi)
    except Exception:
        return None


def pct(v):
    v = np.asarray(v, float)
    if len(v) <= 1:
        return np.full(len(v), 0.5)
    o = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[o] = np.arange(len(v))
    # average ties
    _, inv = np.unique(v, return_inverse=True)
    sums = np.bincount(inv, r)
    cnt = np.bincount(inv)
    return (sums / cnt)[inv] / (len(v) - 1)


# ---- stage: pop lookup ----------------------------------------------------------------------------------------------
def stage_pop(log):
    import pyarrow.csv as pcsv
    cols = ["inchikey14", "pop", "log1p_substances", "log1p_pubmed"]
    t = pcsv.read_csv(POPCSV, convert_options=pcsv.ConvertOptions(include_columns=cols, column_types={"inchikey14": "string"}))
    log(f"read {t.num_rows:,} rows, columns {t.column_names}")
    k = t["inchikey14"].to_pylist()
    pop = t["pop"].to_numpy(zero_copy_only=False).astype(float)
    ls = t["log1p_substances"].to_numpy(zero_copy_only=False).astype(float)
    lp = t["log1p_pubmed"].to_numpy(zero_copy_only=False).astype(float)
    ok = np.isfinite(pop) & np.array([x is not None for x in k])
    by_raw = {}
    for kk, v in zip(np.array(k, dtype=object)[ok], pop[ok]):
        if v > by_raw.get(kk, -1.0):
            by_raw[kk] = float(v)
    summ = {"rows": int(t.num_rows), "rows_with_key_and_pop": int(ok.sum()), "csv_sha256": sha(POPCSV),
            "pop_vs_sum_max_abs_diff": float(np.nanmax(np.abs(ls + lp - pop))), "distinct_inchikey14": len(by_raw),
            "pop_quantiles": {str(q): float(np.nanquantile(pop, q)) for q in (0.1, 0.5, 0.9, 0.99)},
            "pop_zero_share": float(np.mean(pop[ok] == 0))}
    os.makedirs(CACHE, exist_ok=True)
    pickle.dump({"raw": by_raw, "scorer": {}}, open(os.path.join(CACHE, "pop_by_key.pkl"), "wb"))
    json.dump(summ, open(os.path.join(HERE, "pop_summary.json"), "w"), indent=2)
    log("pop " + json.dumps(summ))


class Pop:
    def __init__(self, cx):
        d = pickle.load(open(os.path.join(CACHE, "pop_by_key.pkl"), "rb"))
        self.raw, self.scorer, self.iks = d["raw"], d["scorer"], cx.iks
        self.hit = self.n = 0

    def of(self, items):
        out = np.zeros(len(items))
        for i, (_, _, kind, ident, _) in enumerate(items):
            if kind == "train":
                v = self.scorer.get(ident)
                if v is None:
                    vs = [self.raw[k] for k in self.iks.get(ident, ()) if k in self.raw]
                    v = max(vs) if vs else None
            else:
                v = self.raw.get(ident)
            self.n += 1
            if v is not None:
                self.hit += 1
                out[i] = v
        return out


# ---- stage: eval (once) ---------------------------------------------------------------------------------------------
def stage_eval(log, workers):
    from casmi.cembed import FEATURES_CE
    from casmi.cerank import load_model_ce
    from casmi.pipeline2 import MAX_GUESSES
    from casmi.rerank_features import PairwiseLogistic
    if os.path.exists(os.path.join(HERE, "results.json")):
        raise SystemExit("results.json exists: the evaluation is run once")
    res = {"config_sha256": sha(os.path.join(HERE, "config.json")), "pop_csv_sha256": sha(POPCSV), "w": W}
    cx = e29.Ctx()
    pop = Pop(cx)
    # sub010 (deployed) on E10 + guards: exp29 caches; sub010b on E11: exp32 caches
    F29 = e29.load_F(e29.TRAIN + ["E10_P050", "E10_P070"] + C1)
    s25 = json.load(open("experiments/exp25/sets.json"))
    np10 = set(s25["E10"]["np05_answers"])
    F29["E10_np05"] = {m: x for m, x in F29["E10_P050"].items() if m in np10}
    F32 = e32.load_F(["E11_P050", "E11_P070"])
    np11 = set(json.load(open("experiments/exp31/sets.json"))["E11"]["np05_answers"])
    F32["E11_np05"] = {m: x for m, x in F32["E11_P050"].items() if m in np11}
    m10 = load_model_ce("experiments/exp29/model.json")
    m10b = load_model_ce("experiments/exp32/model_sub010b.json")
    res["models_sha256"] = {"sub010": sha("experiments/exp29/model.json"), "sub010b": sha("experiments/exp32/model_sub010b.json")}
    S, _, _ = e25.scored_sets(log, compute=False)
    S11, leak11, _ = e32.e11_sets(log, compute=False)
    S.update(S11)
    S["E10_np05"], S["E11_np05"] = S["E10_P050"], S["E11_P050"]
    sets = {n: (F29[n], m10) for n in E10 + C1}
    sets.update({n: (F32[n], m10b) for n in E11})

    # learned variant (reported only): sub010's 16 features + pop + pct_pop, L2 1000, exp29 training sets
    tq = [(n, m) for n in e29.TRAIN for m in sorted(F29[n])]
    names = FEATURES_CE + ["pop", "pct_pop"]
    def aug(it, X):
        if not len(X):
            return np.zeros((0, len(names)))
        p = pop.of(it)
        return np.column_stack([X, p, pct(p)])
    trn = []
    for n, m in tq:
        it, X, _, _ = F29[n][m]
        p_ = cx.positive(it, m)
        if p_ is not None and len(X) > 1:
            trn.append((aug(it, X), p_))
    learned = PairwiseLogistic(1000.0, names).fit(trn)
    res["learned_weights"] = dict(zip(names, [round(float(x), 4) for x in learned.w]))
    log("learned (reported only) " + json.dumps(res["learned_weights"]))
    pop.hit = pop.n = 0

    variants = ["base", "pop"] + [f"w{w:g}" for w in W_GRID] + ["learned"]
    M, top1, match = {}, {}, {}

    def ranked_list(n, mid, items, scores):
        d = S[n][0][mid]
        out = [(items[i][2], items[i][3], items[i][4]) for i in cx.order_of(items, scores)[:MAX_GUESSES]]
        have = {x[1] for x in out}
        for k, smi in d["pad"]:
            if len(out) >= MAX_GUESSES:
                break
            if k not in have:
                have.add(k)
                out.append(("train", k, smi))
        return out
    for n, (F, mdl) in sets.items():
        pop.hit = pop.n = 0
        for v in variants:
            M[(n, v)] = {}
        for mid, (it, X, X14, _) in F.items():
            s = mdl.score(X) if len(X) else np.zeros(0)
            p = pop.of(it)
            z = zs(s)
            sc = {"base": s, "pop": z + W * p, "learned": learned.score(aug(it, X)) if len(X) else np.zeros(0)}
            for w in W_GRID:
                sc[f"w{w:g}"] = z + w * p
            for v in variants:
                M[(n, v)][mid] = ranked_list(n, mid, it, sc[v])
        match[n] = {"candidates": pop.n, "with_pop": pop.hit, "share": pop.hit / max(pop.n, 1)}
        top1[n] = float(np.mean([M[(n, "pop")][m][:1] != M[(n, "base")][m][:1] for m in F]))
        log(f"{n}: pop match {match[n]['share']:.3f}; top-1 changed {top1[n]:.3f}")
    res["pop_match"] = match
    res["top1_changed"] = top1

    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okp = os.path.join(CACHE, "official_keys.json")
    src = okp if os.path.exists(okp) else "data/processed/exp32/official_keys.json"
    okeys = json.load(open(src))
    mol = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "rep_smiles"]).to_pydict()
    rep = dict(zip(mol["scoring_ik14"], mol["rep_smiles"]))
    del mol
    ans = {mid: rep.get(mid) for n in sets for mid in sets[n][0]}
    with Pool(workers) as pool:
        acomp = dict(zip(ans, pool.map(_comp, list(ans.values()))))
        cand = sorted({smi for mm in M.values() for lst in mm.values() for kind, _, smi in lst
                       if kind != "train" and smi not in key_cache and smi not in okeys})
        cc = dict(zip(cand, pool.map(_comp, cand, chunksize=64)))
        need = sorted({smi for (n, _), mm in M.items() for mid, lst in mm.items() for kind, _, smi in lst
                       if smi in cc and cc[smi] is not None and cc[smi] == acomp[mid]})
        okeys.update(zip(need, pool.map(_official, need, chunksize=8)))
    os.makedirs(CACHE, exist_ok=True)
    json.dump(okeys, open(okp, "w"))
    log(f"official keys computed for {len(need):,} new same-composition candidates")

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None
    RR = {k: {m: rr(rank(lst, m)) for m, lst in mm.items()} for k, mm in M.items()}

    # baselines must reproduce exp29 (sub010) and exp32 (sub010b)
    r29 = {(r["set"], r["scoring_ik14"]): float(r["rr_exp29"]) for r in csv.DictReader(open("experiments/exp29/per_molecule.csv", encoding="utf-8"))}
    r32 = {(r["set"], r["scoring_ik14"]): float(r["rr_sub010b"]) for r in csv.DictReader(open("experiments/exp32/per_molecule.csv", encoding="utf-8"))}
    eq = {n: all(RR[(n, "base")][m] == (r29 if n in E10 + C1 else r32)[(n, m)] for m in sets[n][0]) for n in sets}
    res["baseline_reproduced"] = eq
    log("baseline reproduced: " + json.dumps(eq))
    if not all(eq.values()):
        json.dump(res, open(os.path.join(HERE, "results_aborted_baseline.json"), "w"), indent=2)
        raise SystemExit("baseline does not reproduce exp29/exp32; no decision taken")

    def comp(n, a, b="base"):
        F = sets[n][0]
        qs = sorted(F)
        d = np.array([RR[(n, a)][m] - RR[(n, b)][m] for m in qs])
        se = e29.cluster_se(d, qs)
        return {"n": len(qs), "base": float(np.mean([RR[(n, b)][m] for m in qs])), a: float(np.mean([RR[(n, a)][m] for m in qs])),
                "gain": float(d.mean()), "se": se, "z": float(d.mean() / se) if se > 0 else None,
                "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
    t = {v: {n: comp(n, v) for n in sets} for v in variants if v != "base"}
    for n in sets:
        log(f"pop {n}: " + json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in t["pop"][n].items()}))
    for v in variants[2:]:
        log(f"{v} (reported): " + json.dumps({n: round(t[v][n]["gain"], 4) for n in sets}))
    res["results"] = t
    p = t["pop"]
    dec = {"c1_E10_P050_gain_gt_3se": p["E10_P050"]["gain"] > ZB * p["E10_P050"]["se"],
           "c2_E11_P050_gain_gt_0": p["E11_P050"]["gain"] > 0,
           "c3_losses_le_0.01": all(-p[n]["gain"] <= 0.01 for n in ["E10_P070"] + C1)}
    dec["rule_met"] = all(dec.values())
    res["decision"] = dec
    log("decision " + json.dumps(dec))
    with open(os.path.join(HERE, "per_molecule.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "scoring_ik14"] + [f"rr_{v}" for v in variants])
        for n in sets:
            for m in sorted(sets[n][0]):
                w.writerow([n, m] + [RR[(n, v)][m] for v in variants])
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2, default=str)
    log("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pop", "eval"], required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.chdir(ROOT)
    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}", flush=True)
    log(f"exp33 config sha256 {sha(os.path.join(HERE, 'config.json'))}")
    stage_pop(log) if args.stage == "pop" else stage_eval(log, args.workers)


if __name__ == "__main__":
    main()
