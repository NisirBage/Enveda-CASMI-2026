"""Assemble data/processed/submission_bundle_v10 (sub010, exp29) = sub006 assets (sub002 tables + fragments_v1) + exp25 V3_deep fingerprint
MLP (fp_model.npz) + exp29 contrastive embedding (ce_model.npz) + exp29 16-feature model (rerank_model_ce.json) + sub010_settings.json.
exp29's pre-registered rule was met. Local only."""

from __future__ import annotations

import hashlib
import json
import os
import shutil

V2, FR, OUT = "data/processed/submission_bundle_v2", "data/processed/fragments_v1", "data/processed/submission_bundle_v10"
FPM = "data/processed/exp25/V3_deep/fp_model.npz"
CEM = "data/processed/exp29/C1/ce_model.npz"
MODEL = "experiments/exp29/model.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main():
    res = json.load(open("experiments/exp29/results.json"))
    if not res["decision"].get("rule_met"):
        raise SystemExit("expected exp29 decision: rule met")
    if sha(CEM) != res["ce_model_sha256"] or sha(FPM) != "dc3719b13aec1febbe23de5c54ef938332fc4fbfc4be4c7da8860bc7389e5ec8":
        raise SystemExit("model weights differ from the ones exp29 evaluated")
    os.makedirs(OUT, exist_ok=True)
    for f in ("structure_map.parquet", "coconut.parquet"):
        shutil.copy2(os.path.join(V2, f), OUT)
    for f in ("frag_index.parquet", "frag_masses.parquet", "frag_manifest.json"):
        shutil.copy2(os.path.join(FR, f), OUT)
    shutil.copy2(FPM, os.path.join(OUT, "fp_model.npz"))
    shutil.copy2(CEM, os.path.join(OUT, "ce_model.npz"))
    shutil.copy2(MODEL, os.path.join(OUT, "rerank_model_ce.json"))
    settings = {"lambda": json.load(open(os.path.join(V2, "sub002_settings.json")))["lambda"], "model": "rerank_model_ce.json",
                "fp_model": "fp_model.npz", "ce_model": "ce_model.npz",
                "source": {"lambda": "submission_bundle_v2/sub002_settings.json (exp05)",
                           "model": f"{MODEL} (sha256 {sha(MODEL)[:12]}; exp29, L2 {res['selected_l2']}; rule met)",
                           "fp_model": f"{FPM} (sha256 {sha(FPM)[:12]}; exp25 V3_deep)",
                           "ce_model": f"{CEM} (sha256 {sha(CEM)[:12]}; exp29_C1 epoch 1, Rachel L40)",
                           "pre_registration": f"experiments/exp29/config.json (sha256 {sha('experiments/exp29/config.json')[:12]})"}}
    json.dump(settings, open(os.path.join(OUT, "sub010_settings.json"), "w"), indent=2)
    files = sorted(f for f in os.listdir(OUT) if f != "assets_manifest.json")
    man = {"script": "scripts/build_sub010_bundle.py", "settings": settings,
           "outputs": {f: {"sha256": sha(os.path.join(OUT, f)), "bytes": os.path.getsize(os.path.join(OUT, f))} for f in files}}
    json.dump(man, open(os.path.join(OUT, "assets_manifest.json"), "w"), indent=2)
    print(json.dumps({f: v["bytes"] for f, v in man["outputs"].items()}, indent=1))


if __name__ == "__main__":
    main()
