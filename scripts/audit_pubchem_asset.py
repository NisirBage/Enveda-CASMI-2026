"""Audit submission_bundle_v3/pubchem.parquet against its source (exp10 candidate table) and its manifest.

Checks: row count = source rows with NP >= tau; same rows in the same order (fast key, SMILES, mass, NP, CID);
no duplicate fast keys or CIDs; no nulls; finite masses; NP >= tau everywhere; sorted by mass; no disconnected SMILES ('.');
no all-zero fingerprints (the generator returns zeros only when RDKit can't parse the SMILES); fingerprints of a random
sample recomputed independently; file hashes equal the manifest. Writes <bundle>/asset_audit.json.

Usage:  python scripts/audit_pubchem_asset.py [--sample 20000]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
B = "data/processed/submission_bundle_v3"
CAND = "data/processed/exp10/pubchem_candidates.parquet"


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=20000)
    args = ap.parse_args()
    from casmi.fingerprints import morgan_fp_bytes

    man = json.load(open(os.path.join(B, "assets_manifest.json")))
    tau = man["settings"]["pubchem_tau"]
    out = {"hashes": {f: {"manifest": v["sha256"], "actual": sha(os.path.join(B, f)), "bytes": os.path.getsize(os.path.join(B, f))}
                      for f, v in man["outputs"].items()}}
    out["hashes_match"] = all(v["manifest"] == v["actual"] for v in out["hashes"].values())
    out["v2_files_identical_to_sub002"] = {f: sha(os.path.join(B, f)) == sha(os.path.join("data/processed/submission_bundle_v2", f))
                                           for f in ("structure_map.parquet", "coconut.parquet")}

    t = pq.read_table(os.path.join(B, "pubchem.parquet"))
    src = pq.read_table(CAND)
    src_np = src["np_score"].to_numpy()
    out["source_rows_total"] = src.num_rows
    out["source_rows_np_ge_tau"] = int((src_np >= tau).sum())
    out["source_rows_excluded_np_lt_tau"] = int((src_np < tau).sum())
    out["source_rows_np_nan"] = int(np.isnan(src_np).sum())
    src = src.filter(pc.greater_equal(src["np_score"], tau))
    out["bundle_rows"] = t.num_rows
    out["count_matches_source"] = t.num_rows == src.num_rows
    out["same_rows_same_order"] = {c: t[c].equals(src[c]) for c in ("fast_ik14", "smiles", "mass", "np_score", "cid")}
    del src
    out["nulls"] = {c: t[c].null_count for c in t.column_names}
    mass = t["mass"].to_numpy()
    nps = t["np_score"].to_numpy()
    out["mass_finite"] = bool(np.all(np.isfinite(mass)))
    out["mass_range"] = [float(mass.min()), float(mass.max())]
    out["mass_sorted"] = bool(np.all(np.diff(mass) >= 0))
    out["np_min"] = float(nps.min())
    out["np_all_ge_tau"] = bool(np.all(nps >= tau))
    out["duplicate_fast_keys"] = t.num_rows - pc.count_distinct(t["fast_ik14"]).as_py()
    out["duplicate_cids"] = t.num_rows - pc.count_distinct(t["cid"]).as_py()
    out["disconnected_smiles"] = int(pc.sum(pc.match_substring(t["smiles"], ".")).as_py() or 0)
    fpa = t["fp"].combine_chunks()
    fp = np.frombuffer(fpa.buffers()[1], np.uint8, count=t.num_rows * 256, offset=fpa.offset * 256).reshape(-1, 256)
    out["zero_fingerprints"] = int((fp.max(axis=1) == 0).sum())
    rng = np.random.default_rng(20261116)
    idx = np.sort(rng.choice(t.num_rows, min(args.sample, t.num_rows), replace=False))
    smi = t["smiles"].take(idx).to_pylist()
    out["fp_sample_recomputed"] = len(idx)
    out["fp_sample_mismatches"] = int(sum(morgan_fp_bytes(s) != fp[i].tobytes() for s, i in zip(smi, idx)))
    out["ok"] = (out["hashes_match"] and all(out["v2_files_identical_to_sub002"].values()) and out["count_matches_source"]
                 and all(out["same_rows_same_order"].values()) and not any(out["nulls"].values()) and out["mass_finite"]
                 and out["mass_sorted"] and out["np_all_ge_tau"] and out["duplicate_fast_keys"] == 0
                 and out["duplicate_cids"] == 0 and out["disconnected_smiles"] == 0 and out["zero_fingerprints"] == 0
                 and out["fp_sample_mismatches"] == 0)
    json.dump(out, open(os.path.join(B, "asset_audit.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
