"""Offline build of the sub005 fragment asset: casmi.fragments.fragment_masses (exp16/exp16b code, unchanged) for every structure that
can be a candidate — the normalized SMILES of submission_bundle_v2/structure_map.parquet (training candidates) and the SMILES of
submission_bundle_v2/coconut.parquet (COCONUT candidates), in that order, each SMILES once.

Outputs in data/processed/fragments_v1/ (written under .tmp, renamed at the end):
  frag_index.parquet   smiles, start (int64), n (int32)       -> masses are rows start .. start + n - 1 of frag_masses
  frag_masses.parquet  mass_e5 (int32): fragment neutral mass x 1e5 (fragment_masses rounds to 1e-5 Da; the integer round-trips
                       exactly to the same float64, which the build asserts for every batch)
  frag_manifest.json   inputs/outputs sha256, counts, versions, runtime
Usage:  python scripts/build_fragment_asset.py [--workers 4] [--limit N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
V2 = "data/processed/submission_bundle_v2"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def _frag(smi):
    from casmi.fragments import fragment_masses
    return fragment_masses(smi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=20000)
    args = ap.parse_args()
    import rdkit
    from casmi.identity import EXPECTED_RDKIT_VERSION  # noqa: F401

    out = "data/processed/fragments_v1" + (f"_smoke{args.limit}" if args.limit else "")
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}", flush=True)
    sm = pq.read_table(f"{V2}/structure_map.parquet", columns=["normalized_smiles"])["normalized_smiles"].to_pylist()
    co = pq.read_table(f"{V2}/coconut.parquet", columns=["smiles"])["smiles"].to_pylist()
    seen, universe = set(), []
    for s in sm + co:
        if s not in seen:
            seen.add(s)
            universe.append(s)
    del seen
    if args.limit:
        universe = universe[: args.limit]
    log(f"{len(universe):,} structures ({len(sm):,} training + {len(co):,} COCONUT, deduplicated)")
    starts, ns, empty, total = [], [], 0, 0
    w = pq.ParquetWriter(os.path.join(tmp, "frag_masses.parquet"), pa.schema([("mass_e5", pa.int32())]), compression="zstd")
    with Pool(args.workers) as pool:
        for b0 in range(0, len(universe), args.batch):
            res = pool.map(_frag, universe[b0:b0 + args.batch], chunksize=64)
            flat = []
            for f in res:
                k = np.rint(f * 1e5).astype(np.int64)
                if not np.array_equal(k / 1e5, f):
                    raise AssertionError("integer encoding does not round-trip")
                if k.size and (k.max() > np.iinfo(np.int32).max):
                    raise AssertionError("mass too large for int32")
                starts.append(total)
                ns.append(len(k))
                total += len(k)
                empty += len(k) == 0
                flat.append(k.astype(np.int32))
            w.write_table(pa.table({"mass_e5": pa.array(np.concatenate(flat) if flat else np.zeros(0, np.int32))}))
            log(f"{min(b0 + args.batch, len(universe)):,}/{len(universe):,} structures, {total:,} fragment masses")
    w.close()
    pq.write_table(pa.table({"smiles": universe, "start": pa.array(np.array(starts, np.int64)), "n": pa.array(np.array(ns, np.int32))}),
                   os.path.join(tmp, "frag_index.parquet"), compression="zstd")
    files = ["frag_index.parquet", "frag_masses.parquet"]
    man = {"script": "scripts/build_fragment_asset.py", "reference": "exp16/exp16b casmi.fragments.fragment_masses (unchanged)",
           "inputs": {"structure_map_sha256": sha(f"{V2}/structure_map.parquet"), "coconut_sha256": sha(f"{V2}/coconut.parquet"),
                      "fragments_py_sha256": sha("src/casmi/fragments.py")},
           "counts": {"structures": len(universe), "fragment_masses": total, "structures_without_fragments": empty},
           "encoding": "mass_e5 = rint(mass * 1e5) as int32; mass = mass_e5 / 1e5 reproduces fragment_masses exactly (asserted)",
           "versions": {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__, "numpy": np.__version__},
           "outputs": {f: {"sha256": sha(os.path.join(tmp, f)), "bytes": os.path.getsize(os.path.join(tmp, f))} for f in files},
           "runtime_seconds": round(time.time() - t0, 1)}
    json.dump(man, open(os.path.join(tmp, "frag_manifest.json"), "w"), indent=2)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    log(json.dumps(man["counts"]) + f" -> {out}")


if __name__ == "__main__":
    main()
