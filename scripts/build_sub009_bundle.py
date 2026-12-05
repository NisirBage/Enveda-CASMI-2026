"""Assemble data/processed/submission_bundle_v9 (sub009, exp26 arm A) = sub006 assets (sub002 tables + fragments_v1) +
exp25 V3_deep fingerprint MLP (fp_model.npz, GPU-trained on Rachel) + exp26 arm-A 14-feature model (rerank_model_fp.json) + sub009_settings.json.
exp26's pre-registered rule was met with arm A chosen. Local only."""

from __future__ import annotations

import hashlib
import json
import os
import shutil

V2, FR, OUT = "data/processed/submission_bundle_v2", "data/processed/fragments_v1", "data/processed/submission_bundle_v9"
FPM = "data/processed/exp25/V3_deep/fp_model.npz"
MODEL = "experiments/exp26/model_A_noE8.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main():
    res = json.load(open("experiments/exp26/results.json"))
    cv = json.load(open("experiments/exp26/cv.json"))
    if res["decision"].get("chosen") != "A_noE8" or not res["decision"]["A"]["met"]:
        raise SystemExit("expected exp26 decision: arm A met and chosen")
    if cv["A_chosen"]["variant"] != "V3_deep" or sha(FPM) != cv["A_noE8"]["V3_deep"]["fp_model_sha256"]:
        raise SystemExit("fp_model.npz differs from the one exp26 evaluated")
    os.makedirs(OUT, exist_ok=True)
    for f in ("structure_map.parquet", "coconut.parquet"):
        shutil.copy2(os.path.join(V2, f), OUT)
    for f in ("frag_index.parquet", "frag_masses.parquet", "frag_manifest.json"):
        shutil.copy2(os.path.join(FR, f), OUT)
    shutil.copy2(FPM, os.path.join(OUT, "fp_model.npz"))
    shutil.copy2(MODEL, os.path.join(OUT, "rerank_model_fp.json"))
    settings = {"lambda": json.load(open(os.path.join(V2, "sub002_settings.json")))["lambda"], "model": "rerank_model_fp.json",
                "fp_model": "fp_model.npz",
                "source": {"lambda": "submission_bundle_v2/sub002_settings.json (exp05)",
                           "model": f"{MODEL} (sha256 {sha(MODEL)[:12]}; exp26 arm A, L2 {cv['A_chosen']['l2']}; rule met)",
                           "fp_model": f"{FPM} (sha256 {sha(FPM)[:12]}; exp25 V3_deep [4096x3], Rachel L40, epoch 28)",
                           "pre_registration": f"experiments/exp26/config.json (sha256 {sha('experiments/exp26/config.json')[:12]})"}}
    json.dump(settings, open(os.path.join(OUT, "sub009_settings.json"), "w"), indent=2)
    files = sorted(f for f in os.listdir(OUT) if f != "assets_manifest.json")
    man = {"script": "scripts/build_sub009_bundle.py", "settings": settings,
           "outputs": {f: {"sha256": sha(os.path.join(OUT, f)), "bytes": os.path.getsize(os.path.join(OUT, f))} for f in files}}
    json.dump(man, open(os.path.join(OUT, "assets_manifest.json"), "w"), indent=2)
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
