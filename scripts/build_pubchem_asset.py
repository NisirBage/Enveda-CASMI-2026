"""Build the sub003 asset bundle: submission_bundle_v2 + pubchem.parquet (exp10's selected configuration).

data/processed/submission_bundle_v3/
  structure_map.parquet, coconut.parquet   copied unchanged from submission_bundle_v2 (sub002)
  pubchem.parquet                          exp10 PubChem candidates with NP >= tau (one row per fast InChIKey14), sorted
                                           by RDKit exact mass: fast_ik14, smiles, mass, np_score, cid, fp (Morgan r2 2048,
                                           packed 256 bytes, same generator as the other assets)
  sub003_settings.json                     lambda (exp05), pubchem tau and mu (exp10 selected), provenance
  assets_manifest.json                     sha256 and sizes of every file, counts, versions, runtime

The parameters are read from experiments/exp10/results.json ("selected"), never typed in. Fingerprints are computed in
chunks and written as separate row groups, so memory stays bounded. Writes atomically (.tmp then rename).

Usage:  python scripts/build_pubchem_asset.py [--workers 6] [--limit N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

V2 = "data/processed/submission_bundle_v2"
CAND = "data/processed/exp10/pubchem_candidates.parquet"
CHUNK = 250_000


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="first N rows only (smoke test; writes to a separate dir)")
    args = ap.parse_args()
    import rdkit
    from casmi.fingerprints import morgan_fp_bytes
    from casmi.identity import EXPECTED_RDKIT_VERSION  # noqa: F401  (fails on a wrong RDKit)

    out = "data/processed/submission_bundle_v3" + (f"_smoke{args.limit}" if args.limit else "")
    res = json.load(open("experiments/exp10/results.json"))
    m = re.fullmatch(r"tau=([-\d.]+),mu=([\d.]+)", res["selected"])
    if not m or not res["selected_vs_off"]["decision_rule_met"]:
        raise SystemExit(f"exp10 selection {res['selected']!r} is not a PubChem configuration that met the rule")
    tau, mu = float(m.group(1)), float(m.group(2))
    lam = json.load(open(os.path.join(V2, "sub002_settings.json")))["lambda"]

    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    for f in ("structure_map.parquet", "coconut.parquet"):
        shutil.copy2(os.path.join(V2, f), os.path.join(out, f))

    t = pq.read_table(CAND)
    t = t.filter(pc.greater_equal(t["np_score"], tau))
    if args.limit:
        t = t.slice(0, args.limit)
    mass = t["mass"].to_numpy()
    assert np.all(np.diff(mass) >= 0), "candidates must be sorted by mass"
    assert len(set(t["fast_ik14"].to_pylist())) == t.num_rows, "one row per fast key"
    t = t.select(["fast_ik14", "smiles", "mass", "np_score", "cid"])
    print(f"[{time.time()-t0:6.1f}s] {t.num_rows:,} PubChem structures with NP >= {tau}", flush=True)

    schema = t.schema.append(pa.field("fp", pa.binary(256)))
    tmp = os.path.join(out, "pubchem.parquet.tmp")
    n_zero = 0
    with pq.ParquetWriter(tmp, schema, compression="zstd") as w, Pool(args.workers) as pool:
        for a in range(0, t.num_rows, CHUNK):
            part = t.slice(a, CHUNK)
            raw = pool.map(morgan_fp_bytes, part["smiles"].to_pylist(), chunksize=1024)
            n_zero += sum(1 for r in raw if not any(r))
            w.write_table(part.append_column("fp", pa.array(raw, pa.binary(256))), row_group_size=CHUNK)
            done = min(a + CHUNK, t.num_rows)
            el = time.time() - t0
            print(f"[{el:6.1f}s] {done:,}/{t.num_rows:,} fingerprints", flush=True)
    os.replace(tmp, os.path.join(out, "pubchem.parquet"))

    settings = {"lambda": lam, "pubchem_tau": tau, "pubchem_mu": mu,
                "source": {"lambda": f"{V2}/sub002_settings.json (exp05 selected)",
                           "pubchem": "experiments/exp10/results.json selected (pre-registered rule met)"}}
    json.dump(settings, open(os.path.join(out, "sub003_settings.json"), "w"), indent=2)
    files = ("structure_map.parquet", "coconut.parquet", "pubchem.parquet", "sub003_settings.json")
    manifest = {
        "script": "scripts/build_pubchem_asset.py", "settings": settings,
        "inputs": {"pubchem_candidates_sha256": sha(CAND), "exp10_results_sha256": sha("experiments/exp10/results.json"),
                   "v2_assets_manifest": json.load(open(os.path.join(V2, "assets_manifest.json")))["outputs"]},
        "outputs": {f: {"sha256": sha(os.path.join(out, f)), "bytes": os.path.getsize(os.path.join(out, f))} for f in files},
        "counts": {"pubchem_rows": t.num_rows, "pubchem_zero_fingerprints": n_zero},
        "versions": {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    json.dump(manifest, open(os.path.join(out, "assets_manifest.json"), "w"), indent=2)
    print(json.dumps(manifest["outputs"], indent=2))
    print(f"zero fingerprints: {n_zero}; runtime {manifest['runtime_seconds']} s")


if __name__ == "__main__":
    main()
