"""Assemble data/processed/submission_bundle_v7 (sub007, exp20 leaderboard probe) = sub002 assets (unchanged) + fragment asset
(fragments_v1) + PubChem NP >= 1 table (exp20) + PubChem fragment asset (fragments_pc_v1) + exp20 model.json + sub007_settings.json.
exp20's decision rule was NOT met; this bundle exists only under experiments/exp20/PROBE_PROTOCOL.md (user decision). Local only."""

from __future__ import annotations

import hashlib
import json
import os
import shutil

V2, FR, OUT = "data/processed/submission_bundle_v2", "data/processed/fragments_v1", "data/processed/submission_bundle_v7"
PCF, PCT = "data/processed/fragments_pc_v1", "data/processed/exp20/pubchem_np1.parquet"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main():
    res = json.load(open("experiments/exp20/results.json"))
    if res["decision"].get("rule_met") is not False or not os.path.exists("experiments/exp20/PROBE_PROTOCOL.md"):
        raise SystemExit("expected exp20 (rule not met) with a probe protocol")
    pcman = json.load(open(os.path.join(PCF, "pcfrag_manifest.json")))
    if pcman["inputs"]["pubchem_np1_sha256"] != sha(PCT):
        raise SystemExit("PubChem fragment asset was built from a different table")
    os.makedirs(OUT, exist_ok=True)
    for f in ("structure_map.parquet", "coconut.parquet"):
        shutil.copy2(os.path.join(V2, f), OUT)
    for f in ("frag_index.parquet", "frag_masses.parquet", "frag_manifest.json"):
        shutil.copy2(os.path.join(FR, f), OUT)
    for f in ("pcfrag_index.parquet", "pcfrag_masses.parquet", "pcfrag_manifest.json"):
        shutil.copy2(os.path.join(PCF, f), OUT)
    shutil.copy2(PCT, os.path.join(OUT, "pubchem_np1.parquet"))
    shutil.copy2("experiments/exp20/model.json", os.path.join(OUT, "rerank_model_pc.json"))
    settings = {"lambda": json.load(open(os.path.join(V2, "sub002_settings.json")))["lambda"], "model": "rerank_model_pc.json",
                "pubchem": "pubchem_np1.parquet", "pubchem_fragments_prefix": "pcfrag",
                "source": {"lambda": "submission_bundle_v2/sub002_settings.json (exp05)",
                           "model": f"experiments/exp20/model.json (sha256 {sha('experiments/exp20/model.json')[:12]}; rule NOT met; probe)",
                           "pubchem": f"data/processed/exp20/pubchem_np1.parquet (sha256 {sha(PCT)[:12]}; sub003 asset rows with NP >= 1)",
                           "protocol": f"experiments/exp20/PROBE_PROTOCOL.md (sha256 {sha('experiments/exp20/PROBE_PROTOCOL.md')[:12]})"}}
    json.dump(settings, open(os.path.join(OUT, "sub007_settings.json"), "w"), indent=2)
    files = sorted(f for f in os.listdir(OUT) if f != "assets_manifest.json")
    man = {"script": "scripts/build_sub007_bundle.py", "settings": settings,
           "outputs": {f: {"sha256": sha(os.path.join(OUT, f)), "bytes": os.path.getsize(os.path.join(OUT, f))} for f in files}}
    json.dump(man, open(os.path.join(OUT, "assets_manifest.json"), "w"), indent=2)
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
