"""exp06b: are COCONUT's gap structures in PubChem at all? Sample-based check through PubChem PUG-REST.

Sample: 200 molecules (seed 20261116) from exp06's rare_gap set: rare NP-like training structures (one public library,
NP score >= 1, test mass range) whose InChIKey first block isn't in COCONUT.
Lookup: PUG-REST fastidentity by SMILES with identity_type=same_connectivity (ignores stereo and isotopes), about 3 requests/s.
Only public compound structures are sent; nothing about the project.
Pre-registered decision: >= 60% found -> full PubChem is worth building; <= 30% -> prioritise candidate generation.

Run from the project root:  python experiments/exp06b/run.py
Writes experiments/exp06b/{results.json, lookups.csv}.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request

import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, N = 20261116, 200
URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/fastidentity/smiles/cids/JSON"
# NOTE: fastidentity doesn't accept InChIKeys (HTTP 400, found on the first attempt), so the lookup sends the
# molecule's representative SMILES with identity_type=same_connectivity (POST body), which ignores stereo/isotopes.


def lookup(smiles: str) -> tuple[str, int]:
    body = urllib.parse.urlencode({"smiles": smiles, "identity_type": "same_connectivity"}).encode()
    req = urllib.request.Request(URL, data=body, headers={"User-Agent": "casmi-coverage-check/1.0",
                                                          "Content-Type": "application/x-www-form-urlencoded"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                cids = json.load(r).get("IdentifierList", {}).get("CID", [])
                return ("found" if cids else "not_found"), len(cids)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "not_found", 0
            if e.code in (429, 503):
                time.sleep(2 + 2 * attempt)
                continue
            return f"http_{e.code}", 0
        except Exception:
            time.sleep(2 + 2 * attempt)
    return "error", 0


def main() -> None:
    t0 = time.time()
    f = pq.read_table("data/processed/splits_v4/molecule_folds.parquet", columns=["scoring_ik14", "np_score", "mass"]).to_pydict()
    m = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "libs", "rep_smiles"]).to_pydict()
    libs = dict(zip(m["scoring_ik14"], m["libs"]))
    rep = dict(zip(m["scoring_ik14"], m["rep_smiles"]))
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14", "inchikey"]).to_pydict()
    ik14s: dict[str, set] = {}
    full: dict[str, str] = {}
    for k, i14, ik in zip(st["scoring_ik14"], st["inchikey14"], st["inchikey"]):
        ik14s.setdefault(k, set()).add(i14)
        full.setdefault(k, ik)
    coco = set(pq.read_table("data/processed/submission_bundle_v2/coconut.parquet", columns=["fast_ik14"])["fast_ik14"].to_pylist())
    gap = sorted(k for k, nps, mass in zip(f["scoring_ik14"], f["np_score"], f["mass"])
                 if 157 <= mass <= 1159 and nps >= 1.0 and len(libs[k]) == 1
                 and libs[k][0] not in ("enveda-180", "enveda-np-examples")
                 and k not in coco and not (ik14s[k] & coco))
    sample = random.Random(SEED).sample(gap, N)

    rows = []
    for i, k in enumerate(sample, 1):
        status, ncid = lookup(rep[k])
        rows.append({"scoring_ik14": k, "inchikey": full[k], "library": libs[k][0], "status": status, "n_cids": ncid})
        time.sleep(0.34)
        if i % 50 == 0:
            print(f"[{time.time()-t0:5.1f}s] {i}/{N}", flush=True)

    with open(os.path.join(HERE, "lookups.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["status"] in ("found", "not_found")]
    if not ok:
        raise SystemExit("no lookups resolved; see lookups.csv")
    found = sum(r["status"] == "found" for r in ok)
    by_lib: dict[str, list] = {}
    for r in ok:
        by_lib.setdefault(r["library"], []).append(r["status"] == "found")
    p = found / len(ok)
    res = {"n_gap_population": len(gap), "n_sampled": N, "n_resolved": len(ok), "n_errors": N - len(ok),
           "found_in_pubchem": found, "share_found": round(p, 4),
           "approx_95ci": [round(max(0, p - 1.96 * (p * (1 - p) / len(ok)) ** 0.5), 3),
                           round(min(1, p + 1.96 * (p * (1 - p) / len(ok)) ** 0.5), 3)],
           "share_found_by_library": {l: [len(v), round(sum(v) / len(v), 3)] for l, v in sorted(by_lib.items())},
           "sample_sha1": hashlib.sha1("\n".join(sample).encode()).hexdigest(),
           "decision_rule": ">= 0.60 -> build full PubChem; <= 0.30 -> candidate generation; in between -> both are partial",
           "runtime_seconds": round(time.time() - t0, 1),
           "date": time.strftime("%Y-%m-%d")}
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
