"""exp36 (deployment, not science): equivalence of sub012's inference (casmi.pcpoprank.rerank_pc_pop on submission_bundle_v12, the
PubChem table and fragments of submission_bundle_v7, pool_popularity.csv) with exp35 on its eight evaluation sets.

Per query: deployed reciprocal rank equals exp35's per_molecule.csv rr_exp35; per-set MRR equals exp35 results.json.
Usage:  .venv/Scripts/python experiments/exp36/equivalence.py   -> experiments/exp36/equivalence.json
"""

from __future__ import annotations

import csv
import json
import os
import pickle
import sys
import time

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "exp05"))
BUNDLE, V7 = "data/processed/submission_bundle_v12", "data/processed/submission_bundle_v7"
POPCSV = "data/external/pubchem_popularity/pool_popularity.csv"


def rr(r):
    return 1.0 / r if r and r <= 25 else 0.0


def main():
    os.chdir(ROOT)
    from casmi.evaluation import peak_memory_mb
    from casmi.fpmodel import FPModel
    from casmi.cembed import CEModel
    from casmi.cerank import query_embeddings
    from casmi.fprank import candidate_fp_maps, predict_queries, query_fp_spectra
    from casmi.fragrank import FragmentAsset, query_spectra
    from casmi.pcpoprank import load_model_pcpop, pubchem_maps, rerank_pc_pop
    from casmi.pcrank import pubchem_smiles
    from casmi.pipeline2 import Config, load_external, score_external
    from casmi.poprank import file_sha256, load_pop, stored_keys
    from casmi.splits import load_query_set
    from run import query_table

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:6.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    st = json.load(open(os.path.join(BUNDLE, "sub012_settings.json")))
    res35 = json.load(open("experiments/exp35/results.json"))["results"]["exp35"]
    committed = {(r["set"], r["scoring_ik14"]): float(r["rr_exp35"])
                 for r in csv.DictReader(open("experiments/exp35/per_molecule.csv", encoding="utf-8"))}
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14"]).to_pydict()
    row_key = dict(zip(sm["row_id"], sm["scoring_ik14"]))
    del sm
    s20 = json.load(open("experiments/exp20/sets.json"))
    s31 = json.load(open("experiments/exp31/sets.json"))
    S = {n: (f"data/processed/exp20/scored_{n}.pkl", s20[n[:2]]["query_rows"]) for n in ("E5_P050", "E5_P070", "E6_P050", "E6_P070", "E7")}
    S["E11_P050"] = ("data/processed/exp32/scored_E11_P050.pkl", s31["E11"]["query_rows"])
    for g, p in (("np_class1", "data/processed/exp12/scored_np_class1.pkl"), ("e180_class1", "data/processed/exp12/scored_e180_class1.pkl")):
        q = load_query_set(g, "v5")
        S[g] = (p, q.queries["row_id"].to_pylist())
        row_key.update(zip(q.queries["row_id"].to_pylist(), q.queries["scoring_ik14"].to_pylist()))
    if file_sha256(os.path.join(V7, st["pubchem"])) != st["pubchem_sha256"]:
        raise SystemExit("PubChem table differs")
    # PubChem candidates for every set first, then the 2.32 M-row table is released (memory on a 8 GB machine)
    ext = load_external(os.path.join(V7, st["pubchem"]))
    SC, EXTS = {}, {}
    for name, (path, rows) in S.items():
        SC[name] = pickle.load(open(path, "rb"))
        EXTS[name] = score_external(SC[name], **ext)
    need_all = set().union(*[pubchem_smiles(e) for e in EXTS.values()])
    pfp, pc_pop = pubchem_maps(ext, np.load(os.path.join(BUNDLE, st["pc_pop"])), need_all)
    del ext
    pc_asset = FragmentAsset(V7, prefix=st["pubchem_fragments_prefix"], only=need_all)
    log(f"PubChem candidates for all sets: {len(need_all):,} structures (fragments loaded once)")
    A = FragmentAsset(BUNDLE)
    model = load_model_pcpop(os.path.join(BUNDLE, st["model"]))
    cem = CEModel.load(os.path.join(BUNDLE, st["ce_model"]))
    fpm = FPModel.load(os.path.join(BUNDLE, st["fp_model"]))
    tfp, cfp = candidate_fp_maps(BUNDLE)
    pop = load_pop(POPCSV, st["pop_sha256"])
    iks = stored_keys(BUNDLE)
    kc = pq.read_table("data/interim/coconut_scoring_keys.parquet")
    key_cache = dict(zip(kc["smiles"].to_pylist(), kc["scoring_ik14"].to_pylist()))
    del kc
    okeys = json.load(open("data/processed/exp35/official_keys.json"))  # exp35 saved the union of the earlier key caches
    log("assets loaded")

    def rank(lst, mid):
        for i, (kind, ident, smi) in enumerate(lst, 1):
            if (ident if kind == "train" else key_cache.get(smi, okeys.get(smi))) == mid:
                return i
        return None

    out = {"reference": "exp35 (results.json, per_molecule.csv)", "bundle_settings": st, "sets": {}}
    for name, (path, rows) in S.items():
        sc = SC.pop(name)
        rs = sorted(rows)
        qt = query_table(np.array(rs, dtype=np.int64), {r: row_key[r] for r in rs})
        spectra = query_spectra(qt, Config())
        fps = query_fp_spectra(qt, Config())
        preds = predict_queries(fpm, fps)
        qemb = query_embeddings(cem, fps)
        external = EXTS.pop(name)
        dep = rerank_pc_pop(sc, external, spectra, preds, qemb, A, pc_asset, st["lambda"], model, cem, tfp, cfp, pfp, pop, iks, pc_pop,
                            st["pop_weight"])
        s = {"queries": len(sc), "rr_equal_exp35": sum(rr(rank(dep[m], m)) == committed[(name, m)] for m in sc)}
        s["mrr_deploy"] = float(np.mean([rr(rank(dep[m], m)) for m in sorted(sc)]))
        s["mrr_exp35"] = res35[name]["exp35"]
        out["sets"][name] = s
        log(f"{name}: " + json.dumps(s))
    out["ranks_identical"] = all(s["rr_equal_exp35"] == s["queries"] and abs(s["mrr_deploy"] - s["mrr_exp35"]) < 1e-12 for s in out["sets"].values())
    out["runtime_seconds"] = round(time.time() - t0, 1)
    out["peak_memory_mb"] = round(peak_memory_mb(), 1)
    json.dump(out, open(os.path.join(HERE, "equivalence.json"), "w"), indent=2)
    log(f"ranks identical: {out['ranks_identical']}")


if __name__ == "__main__":
    main()
