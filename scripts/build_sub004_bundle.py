"""Assemble data/processed/submission_bundle_v4 = sub002 assets (unchanged) + generated-candidate asset (generated_v1)
+ sub004_settings.json (lambda from sub002, mu_g from exp12's selected value). Records sha256 of every file. Local only."""

from __future__ import annotations

import hashlib
import json
import os
import shutil

V2, GEN, OUT = "data/processed/submission_bundle_v2", "data/processed/generated_v1", "data/processed/submission_bundle_v4"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main():
    res = json.load(open("experiments/exp12/results.json"))
    if not res["decision"]["rule_met"]:
        raise SystemExit("exp12 decision rule not met")
    os.makedirs(OUT, exist_ok=True)
    for f in ("structure_map.parquet", "coconut.parquet"):
        shutil.copy2(os.path.join(V2, f), OUT)
    for f in ("gen_parents.parquet", "gen_provenance.parquet", "gen_products.parquet", "gen_rules.json", "gen_manifest.json"):
        shutil.copy2(os.path.join(GEN, f), OUT)
    settings = {"lambda": json.load(open(os.path.join(V2, "sub002_settings.json")))["lambda"], "mu_g": res["selected_mu_g"],
                "source": {"lambda": "submission_bundle_v2/sub002_settings.json (exp05)", "mu_g": "experiments/exp12/results.json selected_mu_g"}}
    json.dump(settings, open(os.path.join(OUT, "sub004_settings.json"), "w"), indent=2)
    files = sorted(f for f in os.listdir(OUT) if f != "assets_manifest.json")
    man = {"script": "scripts/build_sub004_bundle.py", "settings": settings,
           "outputs": {f: {"sha256": sha(os.path.join(OUT, f)), "bytes": os.path.getsize(os.path.join(OUT, f))} for f in files}}
    json.dump(man, open(os.path.join(OUT, "assets_manifest.json"), "w"), indent=2)
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
