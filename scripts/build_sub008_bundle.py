"""Assemble data/processed/submission_bundle_v8 (sub008, exp24 leaderboard probe) = sub006 assets (sub002 tables + fragments_v1) +
exp23 fingerprint MLP (fp_model.npz) + exp23 14-feature model.json + sub008_settings.json.
exp22/exp23 decision rules were NOT met; this bundle exists only under experiments/exp24/PROBE_PROTOCOL.md (user decision). Local only."""

from __future__ import annotations

import hashlib
import json
import os
import shutil

V2, FR, OUT = "data/processed/submission_bundle_v2", "data/processed/fragments_v1", "data/processed/submission_bundle_v8"
FPM = "data/processed/exp23/fp_model.npz"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main():
    res = json.load(open("experiments/exp23/results.json"))
    if res["decision"].get("rule_met") is not False or not os.path.exists("experiments/exp24/PROBE_PROTOCOL.md"):
        raise SystemExit("expected exp23 (rule not met) with a probe protocol")
    if res["fp_model_sha256"] != sha(FPM):
        raise SystemExit("fp_model.npz differs from the one exp23 evaluated")
    os.makedirs(OUT, exist_ok=True)
    for f in ("structure_map.parquet", "coconut.parquet"):
        shutil.copy2(os.path.join(V2, f), OUT)
    for f in ("frag_index.parquet", "frag_masses.parquet", "frag_manifest.json"):
        shutil.copy2(os.path.join(FR, f), OUT)
    shutil.copy2(FPM, os.path.join(OUT, "fp_model.npz"))
    shutil.copy2("experiments/exp23/model.json", os.path.join(OUT, "rerank_model_fp.json"))
    settings = {"lambda": json.load(open(os.path.join(V2, "sub002_settings.json")))["lambda"], "model": "rerank_model_fp.json",
                "fp_model": "fp_model.npz",
                "source": {"lambda": "submission_bundle_v2/sub002_settings.json (exp05)",
                           "model": f"experiments/exp23/model.json (sha256 {sha('experiments/exp23/model.json')[:12]}; rule NOT met; probe)",
                           "fp_model": f"{FPM} (sha256 {sha(FPM)[:12]}; exp23 epoch 19)",
                           "protocol": f"experiments/exp24/PROBE_PROTOCOL.md (sha256 {sha('experiments/exp24/PROBE_PROTOCOL.md')[:12]})"}}
    json.dump(settings, open(os.path.join(OUT, "sub008_settings.json"), "w"), indent=2)
    files = sorted(f for f in os.listdir(OUT) if f != "assets_manifest.json")
    man = {"script": "scripts/build_sub008_bundle.py", "settings": settings,
           "outputs": {f: {"sha256": sha(os.path.join(OUT, f)), "bytes": os.path.getsize(os.path.join(OUT, f))} for f in files}}
    json.dump(man, open(os.path.join(OUT, "assets_manifest.json"), "w"), indent=2)
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
