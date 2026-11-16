"""Build the offline assets for casmi.pipeline2, so inference needs no RDKit.

Output: data/processed/submission_bundle_v2/
  structure_map.parquet  normalized_smiles, scoring_ik14, exact_mass, inchikey14, fp (fixed_size_binary[256])
                         one row per training source SMILES (277,566)
  coconut.parquet        smiles, fast_ik14, exact_mass, fp (fixed_size_binary[256]), coconut_id
                         COCONUT 2026-11, one row per fast InChIKey14 (the first in stable mass order, as in exp04), sorted by mass
  assets_manifest.json   input hashes, counts, versions

Fingerprint: Morgan radius 2, 2048 bits (rdFingerprintGenerator, RDKit 2026.03.3), packed as 256 bytes (RDKit bit order).

Usage:  python scripts/build_submission_assets.py [--workers 4]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

OUT = "data/processed/submission_bundle_v2"
FP_BYTES = 256
_gen = None


def _fp(smiles: str) -> bytes:
    global _gen
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    if _gen is None:
        _gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return bytes(FP_BYTES)
    arr = np.zeros((2048,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(_gen.GetFingerprint(m), arr)
    return np.packbits(arr).tobytes()


def fps(smiles: list[str], workers: int) -> pa.Array:
    with Pool(workers) as pool:
        out = pool.map(_fp, smiles, chunksize=1024)
    return pa.array(out, type=pa.binary(FP_BYTES))


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    import rdkit
    from casmi.identity import EXPECTED_RDKIT_VERSION  # noqa: F401  (fails on a wrong RDKit)

    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    st = pq.read_table("data/interim/structures.parquet",
                       columns=["normalized_smiles", "scoring_ik14", "exact_mass", "inchikey14"])
    st = st.append_column("fp", fps(st["normalized_smiles"].to_pylist(), args.workers))
    pq.write_table(st, os.path.join(OUT, "structure_map.parquet"), compression="zstd")
    print(f"[{time.time()-t0:6.1f}s] structure_map: {st.num_rows:,} rows", flush=True)
    del st

    co = pq.read_table("data/interim/coconut_structures.parquet", columns=["coconut_id", "smiles", "fast_ik14", "exact_mass"])
    co = co.filter(pc.is_valid(co["fast_ik14"]))
    order = np.argsort(co["exact_mass"].to_numpy(), kind="stable")
    co = co.take(pa.array(order))
    fast = co["fast_ik14"].to_pylist()
    seen, keep = set(), []
    for i, f in enumerate(fast):
        if f not in seen:
            seen.add(f)
            keep.append(i)
    co = co.take(pa.array(keep))
    co = co.append_column("fp", fps(co["smiles"].to_pylist(), args.workers))
    pq.write_table(co, os.path.join(OUT, "coconut.parquet"), compression="zstd")
    print(f"[{time.time()-t0:6.1f}s] coconut: {co.num_rows:,} rows (one per fast key)", flush=True)

    manifest = {
        "script": "scripts/build_submission_assets.py",
        "fingerprint": "Morgan r2 2048 (rdFingerprintGenerator), packbits",
        "inputs": {"structures_parquet_sha256": sha("data/interim/structures.parquet"),
                   "coconut_zip_sha256": json.load(open("data/interim/coconut_manifest.json"))["input"]["sha256"]},
        "outputs": {f: {"sha256": sha(os.path.join(OUT, f)), "bytes": os.path.getsize(os.path.join(OUT, f))}
                    for f in ("structure_map.parquet", "coconut.parquet")},
        "counts": {"coconut_rows": co.num_rows},
        "versions": {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT, "assets_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest["outputs"], indent=2))


if __name__ == "__main__":
    main()
