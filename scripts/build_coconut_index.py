"""M6: index the COCONUT natural-product database for candidate generation.

Input:  data/external/coconut/coconut_csv_lite-11-2026.zip (CC0, from coconut.naturalproducts.net/download)
        It's read in place, straight from the zip member. Nothing is extracted or executed.
Output: data/interim/coconut_structures.parquet, one row per COCONUT entry:
          coconut_id, smiles (largest fragment; what we'd submit), smiles_raw (as distributed), was_multicomponent,
          fast_ik14 (standard InChIKey first block of `smiles`, without tautomer canonicalization),
          heavy_atom_composition, exact_mass, formal_charge, seconds,
          in_train_fast (fast_ik14 equals a training structure's supplied inchikey14)
        data/interim/coconut_manifest.json  (input sha256, columns seen, versions, counts, runtime)

Why no scoring key here: the official key (stereo strip + tautomer canonicalization) averaged 194 ms per COCONUT
structure in a 2,000-row smoke test (median 11 ms, p99 3.2 s). That's about 10 h for the whole database on this machine.
Only structures that fall in a query's mass window need it, so scoring keys are computed lazily for those candidates
and cached (casmi.coconut). The fast key is used for cheap dedup and coverage pre-checks only.

Usage:  python scripts/build_coconut_index.py [--workers 4] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import sys
import time
import zipfile
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

ZIP = "data/external/coconut/coconut_csv_lite-11-2026.zip"
OUT = "data/interim/coconut_structures.parquet"
SMILES_COLS = ("canonical_smiles", "smiles", "SMILES", "Smiles")
ID_COLS = ("identifier", "coconut_id", "id", "ID")

_chooser = None


def _worker(raw: str):
    """Largest fragment (a salt's InChIKey differs from its parent's), exact mass, fast InChIKey14."""
    global _chooser
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    t0 = time.perf_counter()
    try:
        mol = Chem.MolFromSmiles(raw)
        if mol is None:
            return None, None, None, float("nan"), 0, time.perf_counter() - t0
        if "." in raw:
            if _chooser is None:
                _chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
            mol = _chooser.choose(mol)
        smiles = Chem.MolToSmiles(mol) if "." in raw else raw
        fast = Chem.MolToInchiKey(mol)[:14] or None
        counts: dict[str, int] = {}
        for a in mol.GetAtoms():
            if a.GetSymbol() != "H":
                counts[a.GetSymbol()] = counts.get(a.GetSymbol(), 0) + 1
        hac = ";".join(f"{e}{n}" for e, n in sorted(counts.items()))
        return smiles, fast, hac, ExactMolWt(mol), sum(a.GetFormalCharge() for a in mol.GetAtoms()), time.perf_counter() - t0
    except Exception:
        return None, None, None, float("nan"), 0, time.perf_counter() - t0


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import rdkit
    from casmi.identity import EXPECTED_RDKIT_VERSION  # noqa: F401  (fails on a wrong RDKit)

    t0 = time.time()
    csv.field_size_limit(1 << 26)
    with zipfile.ZipFile(ZIP) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if len(members) != 1:
            raise SystemExit(f"expected one CSV in {ZIP}, found {members}")
        with zf.open(members[0]) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", newline=""))
            cols = reader.fieldnames or []
            scol = next((c for c in SMILES_COLS if c in cols), None)
            icol = next((c for c in ID_COLS if c in cols), None)
            if scol is None:
                raise SystemExit(f"no SMILES column among {cols}")
            ids, smiles = [], []
            for row in reader:
                s = (row.get(scol) or "").strip()
                if s:
                    ids.append(row.get(icol) if icol else str(len(ids)))
                    smiles.append(s)
                if args.limit and len(smiles) >= args.limit:
                    break
    print(f"[{time.time()-t0:6.1f}s] read {len(smiles):,} rows from {members[0]} (smiles {scol!r}, id {icol!r})", flush=True)

    res = []
    with Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap(_worker, smiles, chunksize=512), 1):
            res.append(r)
            if k % 100000 == 0:
                print(f"[{time.time()-t0:6.1f}s]   {k:,}/{len(smiles):,}", flush=True)
    parent, fast, hac, mass, charge, dts = zip(*res)
    del res

    train_ik14 = set(pq.read_table("data/interim/structures.parquet", columns=["inchikey14"])["inchikey14"].to_pylist())
    table = pa.table({
        "coconut_id": pa.array(ids, pa.string()), "smiles": pa.array(parent, pa.string()),
        "smiles_raw": pa.array(smiles, pa.string()), "was_multicomponent": pa.array(["." in s for s in smiles]),
        "fast_ik14": pa.array(fast, pa.string()), "heavy_atom_composition": pa.array(hac, pa.string()),
        "exact_mass": pa.array(mass, pa.float64()), "formal_charge": pa.array(charge, pa.int32()),
        "seconds": pa.array(dts, pa.float64()),
        "in_train_fast": pa.array([f in train_ik14 for f in fast]),
    })
    suffix = "" if args.limit is None else f".limit{args.limit}"
    pq.write_table(table, OUT.replace(".parquet", f"{suffix}.parquet"), compression="zstd")

    valid = [f for f in fast if f]
    uniq = set(valid)
    m = np.array(mass)
    d = np.array(dts)
    manifest = {
        "script": "scripts/build_coconut_index.py", "args": vars(args),
        "input": {"path": ZIP, "member": members[0], "sha256": sha256(ZIP), "size_bytes": os.path.getsize(ZIP),
                  "columns": cols, "smiles_column": scol, "id_column": icol, "release": "COCONUT 2026-11",
                  "source": "https://coconut.s3.uni-jena.de/prod/downloads/2026-11/coconut_csv_lite-11-2026.zip",
                  "licence": "CC0"},
        "versions": {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__},
        "counts": {"rows": len(smiles), "unparseable": len(smiles) - len(valid),
                   "multicomponent_reduced_to_largest_fragment": sum("." in s for s in smiles),
                   "distinct_fast_ik14": len(uniq), "distinct_fast_ik14_in_train": len(uniq & train_ik14),
                   "rows_in_test_mass_range_157_1159": int(np.sum((m >= 157) & (m <= 1159)))},
        "seconds_per_row": {"median_ms": round(float(np.median(d)) * 1000, 2), "mean_ms": round(float(d.mean()) * 1000, 2)},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(OUT.replace("coconut_structures.parquet", f"coconut_manifest{suffix}.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest["counts"], indent=2), json.dumps(manifest["seconds_per_row"]), flush=True)


if __name__ == "__main__":
    main()
