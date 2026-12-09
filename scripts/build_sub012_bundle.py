"""Assemble data/processed/submission_bundle_v12 (sub012, exp35) = bundle v11's fragment and structure tables + V3c / C1c (exp35) +
the exp35 17-feature model + pc_pop.npy (aligned to pubchem_np1 rows) + sub012_settings.json.

Not copied: pubchem_np1.parquet and the PubChem fragment asset (pcfrag_*), read from the existing private dataset casmi26-bundle-v7,
and pool_popularity.csv, read from the public dataset dmitriigluzdov/casmi26-pubchem-popularity-prior; the notebook checks their sha256.
exp35's pre-registered rule was met. Local only."""

from __future__ import annotations

import hashlib
import json
import os
import shutil

V11, V7, OUT = "data/processed/submission_bundle_v11", "data/processed/submission_bundle_v7", "data/processed/submission_bundle_v12"
POPCSV = "data/external/pubchem_popularity/pool_popularity.csv"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main():
    res = json.load(open("experiments/exp35/results.json"))
    if not res["decision"].get("rule_met"):
        raise SystemExit("expected exp35 decision: rule met")
    fpm, cem, model, pcp = ("data/processed/exp35/V3c/fp_model.npz", "data/processed/exp35/C1c/ce_model.npz",
                            "experiments/exp35/model_exp35.json", "data/processed/exp35/pc_pop.npy")
    if sha(fpm) != res["v3c_sha256"] or sha(cem) != res["c1c_sha256"] or sha(pcp) != res["pc_pop_sha256"]:
        raise SystemExit("V3c, C1c or pc_pop differ from the ones exp35 evaluated")
    np1 = json.load(open("experiments/exp35/pcpop_summary.json"))["pubchem_np1_sha256"]
    v7 = json.load(open(os.path.join(V7, "assets_manifest.json")))["outputs"]
    if sha(os.path.join(V7, "pubchem_np1.parquet")) != np1:
        raise SystemExit("bundle v7 pubchem_np1.parquet differs from the table exp35 used")
    os.makedirs(OUT, exist_ok=True)
    for f in ("structure_map.parquet", "coconut.parquet", "frag_index.parquet", "frag_masses.parquet", "frag_manifest.json"):
        shutil.copy2(os.path.join(V11, f), OUT)
    shutil.copy2(fpm, os.path.join(OUT, "fp_model.npz"))
    shutil.copy2(cem, os.path.join(OUT, "ce_model.npz"))
    shutil.copy2(model, os.path.join(OUT, "rerank_model_pcpop.json"))
    shutil.copy2(pcp, os.path.join(OUT, "pc_pop.npy"))
    s11 = json.load(open(os.path.join(V11, "sub011_settings.json")))
    settings = {"lambda": s11["lambda"], "model": "rerank_model_pcpop.json", "fp_model": "fp_model.npz", "ce_model": "ce_model.npz",
                "pop_weight": res["w"], "pop_file": "pool_popularity.csv", "pop_sha256": s11["pop_sha256"],
                "pc_pop": "pc_pop.npy", "pubchem": "pubchem_np1.parquet", "pubchem_sha256": np1,
                "pubchem_fragments_prefix": "pcfrag",
                "pcfrag_sha256": {f: v7[f]["sha256"] for f in ("pcfrag_index.parquet", "pcfrag_masses.parquet")},
                "inputs_from_other_datasets": {"pubchem_np1.parquet, pcfrag_*": "private nisirsanangbage/casmi26-bundle-v7",
                                               "pool_popularity.csv": "public dmitriigluzdov/casmi26-pubchem-popularity-prior (version 13)"},
                "source": {"lambda": s11["source"]["lambda"],
                           "fp_model": f"{fpm} (sha256 {sha(fpm)[:12]}; exp35 V3c, Rachel)",
                           "ce_model": f"{cem} (sha256 {sha(cem)[:12]}; exp35 C1c, Rachel)",
                           "model": f"{model} (sha256 {sha(model)[:12]}; exp35, L2 {res['l2']}; rule met)",
                           "pc_pop": f"{pcp} (sha256 {sha(pcp)[:12]}; exp35 pcpop)",
                           "pre_registration": f"experiments/exp35/config.json (sha256 {sha('experiments/exp35/config.json')[:12]})"}}
    json.dump(settings, open(os.path.join(OUT, "sub012_settings.json"), "w"), indent=2)
    files = sorted(f for f in os.listdir(OUT) if f != "assets_manifest.json")
    man = {"script": "scripts/build_sub012_bundle.py", "settings": settings,
           "outputs": {f: {"sha256": sha(os.path.join(OUT, f)), "bytes": os.path.getsize(os.path.join(OUT, f))} for f in files}}
    json.dump(man, open(os.path.join(OUT, "assets_manifest.json"), "w"), indent=2)
    print(json.dumps({f: v["bytes"] for f, v in man["outputs"].items()}, indent=1))


if __name__ == "__main__":
    main()
