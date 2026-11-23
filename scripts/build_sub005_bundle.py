"""Assemble data/processed/submission_bundle_v5 = sub002 assets (unchanged) + fragment asset (fragments_v1) + sub005_settings.json
(lambda from sub002; fragment weight b from exp16b's selected rule, which must have met its decision rule). Local only."""

from __future__ import annotations

import hashlib
import json
import os
import shutil

V2, FR, OUT = "data/processed/submission_bundle_v2", "data/processed/fragments_v1", "data/processed/submission_bundle_v5"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main():
    res = json.load(open("experiments/exp16b/results.json"))
    sel = res["selected_rule"]
    if not res["decision"].get("rule_met") or not sel.startswith("LIN_"):
        raise SystemExit("exp16b did not select a LIN rule that met its decision rule")
    os.makedirs(OUT, exist_ok=True)
    for f in ("structure_map.parquet", "coconut.parquet"):
        shutil.copy2(os.path.join(V2, f), OUT)
    for f in ("frag_index.parquet", "frag_masses.parquet", "frag_manifest.json"):
        shutil.copy2(os.path.join(FR, f), OUT)
    settings = {"lambda": json.load(open(os.path.join(V2, "sub002_settings.json")))["lambda"], "fragment_weight_b": float(sel.split("_")[1]),
                "source": {"lambda": "submission_bundle_v2/sub002_settings.json (exp05)",
                           "fragment_weight_b": f"experiments/exp16b/results.json selected_rule {sel} (decision rule met)"}}
    json.dump(settings, open(os.path.join(OUT, "sub005_settings.json"), "w"), indent=2)
    files = sorted(f for f in os.listdir(OUT) if f != "assets_manifest.json")
    man = {"script": "scripts/build_sub005_bundle.py", "settings": settings,
           "outputs": {f: {"sha256": sha(os.path.join(OUT, f)), "bytes": os.path.getsize(os.path.join(OUT, f))} for f in files}}
    json.dump(man, open(os.path.join(OUT, "assets_manifest.json"), "w"), indent=2)
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
