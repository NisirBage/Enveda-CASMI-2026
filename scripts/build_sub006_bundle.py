"""Assemble data/processed/submission_bundle_v6 = sub002 assets (unchanged) + fragment asset (fragments_v1) + exp18 model.json +
sub006_settings.json (lambda from sub002; model from exp18, which must have met its decision rule). Local only."""

from __future__ import annotations

import hashlib
import json
import os
import shutil

V2, FR, OUT = "data/processed/submission_bundle_v2", "data/processed/fragments_v1", "data/processed/submission_bundle_v6"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main():
    res = json.load(open("experiments/exp18/results.json"))
    if not res["decision"].get("rule_met"):
        raise SystemExit("exp18 decision rule not met")
    os.makedirs(OUT, exist_ok=True)
    for f in ("structure_map.parquet", "coconut.parquet"):
        shutil.copy2(os.path.join(V2, f), OUT)
    for f in ("frag_index.parquet", "frag_masses.parquet", "frag_manifest.json"):
        shutil.copy2(os.path.join(FR, f), OUT)
    shutil.copy2("experiments/exp18/model.json", os.path.join(OUT, "rerank_model.json"))
    settings = {"lambda": json.load(open(os.path.join(V2, "sub002_settings.json")))["lambda"], "model": "rerank_model.json",
                "source": {"lambda": "submission_bundle_v2/sub002_settings.json (exp05)",
                           "model": f"experiments/exp18/model.json (sha256 {sha('experiments/exp18/model.json')[:12]}; decision rule met)"}}
    json.dump(settings, open(os.path.join(OUT, "sub006_settings.json"), "w"), indent=2)
    files = sorted(f for f in os.listdir(OUT) if f != "assets_manifest.json")
    man = {"script": "scripts/build_sub006_bundle.py", "settings": settings,
           "outputs": {f: {"sha256": sha(os.path.join(OUT, f)), "bytes": os.path.getsize(os.path.join(OUT, f))} for f in files}}
    json.dump(man, open(os.path.join(OUT, "assets_manifest.json"), "w"), indent=2)
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
