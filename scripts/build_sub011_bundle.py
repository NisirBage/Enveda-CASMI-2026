"""Assemble data/processed/submission_bundle_v11 (sub011, exp33) = submission_bundle_v10 (sub010) + sub011_settings.json.

The popularity file (pool_popularity.csv) is not copied: the Kaggle notebook reads it from the attached public dataset
dmitriigluzdov/casmi26-pubchem-popularity-prior and checks its sha256 against the file exp33 evaluated. exp33's pre-registered rule
was met. Local only."""

from __future__ import annotations

import hashlib
import json
import os
import shutil

V10, OUT = "data/processed/submission_bundle_v10", "data/processed/submission_bundle_v11"
POPCSV = "data/external/pubchem_popularity/pool_popularity.csv"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main():
    res = json.load(open("experiments/exp33/results.json"))
    if not res["decision"].get("rule_met"):
        raise SystemExit("expected exp33 decision: rule met")
    if sha(POPCSV) != res["pop_csv_sha256"] or res["models_sha256"]["sub010"] != sha("experiments/exp29/model.json"):
        raise SystemExit("popularity file or sub010 model differs from the ones exp33 evaluated")
    v10 = json.load(open(os.path.join(V10, "assets_manifest.json")))["outputs"]
    for f, v in v10.items():
        if sha(os.path.join(V10, f)) != v["sha256"]:
            raise SystemExit(f"bundle v10 file changed: {f}")
    os.makedirs(OUT, exist_ok=True)
    for f in v10:
        if f != "sub010_settings.json":
            shutil.copy2(os.path.join(V10, f), OUT)
    s10 = json.load(open(os.path.join(V10, "sub010_settings.json")))
    settings = {**{k: s10[k] for k in ("lambda", "model", "fp_model", "ce_model")},
                "pop_weight": res["w"], "pop_file": "pool_popularity.csv", "pop_sha256": res["pop_csv_sha256"],
                "pop_dataset": "dmitriigluzdov/casmi26-pubchem-popularity-prior (version 13; attached, not re-uploaded)",
                "source": {**s10["source"],
                           "pop": f"exp33 (rule met): score = z(sub010) + {res['w']} x pop; pre-registration experiments/exp33/config.json "
                                  f"(sha256 {sha('experiments/exp33/config.json')[:12]})"}}
    json.dump(settings, open(os.path.join(OUT, "sub011_settings.json"), "w"), indent=2)
    files = sorted(f for f in os.listdir(OUT) if f != "assets_manifest.json")
    man = {"script": "scripts/build_sub011_bundle.py", "settings": settings,
           "outputs": {f: {"sha256": sha(os.path.join(OUT, f)), "bytes": os.path.getsize(os.path.join(OUT, f))} for f in files}}
    json.dump(man, open(os.path.join(OUT, "assets_manifest.json"), "w"), indent=2)
    print(json.dumps({f: v["bytes"] for f, v in man["outputs"].items()}, indent=1))


if __name__ == "__main__":
    main()
