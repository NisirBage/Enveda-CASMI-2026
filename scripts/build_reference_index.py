"""M2: build the molecule-level reference index for train.parquet.

Reads only metadata columns (never the peak arrays), assigns every training spectrum its official
scoring key (scoring IK14, from casmi.identity), and writes:

  data/interim/spectra_meta.parquet   one row per training spectrum (row_id = global row index)
  data/interim/structures.parquet     one row per distinct source SMILES
  data/interim/molecules.parquet      one row per scoring IK14 (the evaluation identity)
  data/interim/reference_index_manifest.json   inputs, versions, runtime, summary statistics

Usage (from the project root):
  python scripts/build_reference_index.py [--workers 10] [--limit-row-groups N] [--out data/interim]

--limit-row-groups is for smoke tests only; its outputs must not be used downstream.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

TRAIN = "data/raw/train.parquet"
META_COLUMNS = [
    "ingest_lib", "normalized_smiles", "inchikey", "inchikey14", "molecular_formula",
    "ionization_mode", "instrument_type", "adduct", "precursor_mz", "precursor_error_ppm",
    "num_peaks", "collision_energy_orig_units",
]
TIMSTOF_LIBS = {"enveda-180", "enveda-np-examples"}
# The ten adducts the hidden test set can contain (Kaggle Data page).
TEST_ADDUCTS = [
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
    "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
]


def _canon_worker(smiles: str):
    # Imported inside the worker so the RDKit version check runs in every process.
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    from casmi.identity import canonicalize_smiles_to_ik14, heavy_atom_composition

    t0 = time.perf_counter()
    ik14 = canonicalize_smiles_to_ik14(smiles)
    dt = time.perf_counter() - t0
    hac = heavy_atom_composition(smiles)
    mol = Chem.MolFromSmiles(smiles)
    mass = ExactMolWt(mol) if mol is not None else float("nan")
    charge = sum(a.GetFormalCharge() for a in mol.GetAtoms()) if mol is not None else 0
    hac_str = ";".join(f"{e}{n}" for e, n in hac) if hac else None
    return ik14, hac_str, mass, charge, dt


def sha256_file(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit-row-groups", type=int, default=None)
    ap.add_argument("--out", default="data/interim")
    ap.add_argument("--skip-hash", action="store_true")
    args = ap.parse_args()

    import rdkit
    from casmi.identity import EXPECTED_RDKIT_VERSION  # fails fast on version mismatch

    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    pf = pq.ParquetFile(TRAIN)
    n_rg = pf.num_row_groups if args.limit_row_groups is None else min(args.limit_row_groups, pf.num_row_groups)

    # ---- 1. spectrum-level metadata --------------------------------------------------------
    parts, offset = [], 0
    for i in range(n_rg):
        t = pf.read_row_group(i, columns=META_COLUMNS)
        t = t.append_column("row_id", pa.array(np.arange(offset, offset + t.num_rows, dtype=np.int64)))
        offset += t.num_rows
        parts.append(t)
    spectra = pa.concat_tables(parts)
    del parts
    print(f"[{time.time()-t_start:7.1f}s] read {spectra.num_rows:,} spectrum metadata rows from {n_rg} row groups", flush=True)

    is_tims = pc.is_in(spectra["ingest_lib"], pa.array(sorted(TIMSTOF_LIBS)))
    spectra = spectra.append_column("is_timstof", is_tims)

    # ---- 2. distinct source SMILES -> scoring identity ---------------------------------------
    uniq_smiles = pc.unique(spectra["normalized_smiles"]).to_pylist()
    print(f"[{time.time()-t_start:7.1f}s] {len(uniq_smiles):,} distinct SMILES; canonicalizing with {args.workers} workers", flush=True)
    suffix = "" if args.limit_row_groups is None else f".smoke{n_rg}"
    cache_path = os.path.join(args.out, f"_canon_cache{suffix}.parquet")
    t_canon = time.time()
    cached = pq.read_table(cache_path) if os.path.exists(cache_path) else None
    if cached is not None and cached["normalized_smiles"].to_pylist() == uniq_smiles:
        structures = cached
        print(f"[{time.time()-t_start:7.1f}s] reusing canonicalization cache {cache_path}", flush=True)
    else:
        results = []
        with Pool(args.workers) as pool:
            for k, r in enumerate(pool.imap(_canon_worker, uniq_smiles, chunksize=256), 1):
                results.append(r)
                if k % 20000 == 0:
                    el = time.time() - t_canon
                    print(f"[{time.time()-t_start:7.1f}s]   {k:,}/{len(uniq_smiles):,} ({el/k*1000:.2f} ms/structure wall)", flush=True)
        ik14s, hacs, masses, charges, dts = zip(*results)
        del results
        structures = pa.table({
            "normalized_smiles": pa.array(uniq_smiles, pa.string()),
            "scoring_ik14": pa.array(ik14s, pa.string()),
            "heavy_atom_composition": pa.array(hacs, pa.string()),
            "exact_mass": pa.array(masses, pa.float64()),
            "formal_charge": pa.array(charges, pa.int32()),
            "canon_seconds": pa.array(dts, pa.float64()),
        })
        pq.write_table(structures, cache_path, compression="zstd")
    canon_wall = time.time() - t_canon
    ik14s = structures["scoring_ik14"].to_pylist()
    dts = structures["canon_seconds"].to_numpy()

    # attach scoring key to each spectrum
    idx = pc.index_in(spectra["normalized_smiles"], value_set=structures["normalized_smiles"])
    spectra = spectra.append_column("scoring_ik14", pc.take(structures["scoring_ik14"], idx))

    # per-structure supplied identifiers (first occurrence; the earlier audit claimed they are consistent)
    first = spectra.group_by("normalized_smiles", use_threads=False).aggregate([
        ("inchikey", "first"), ("inchikey14", "first"), ("molecular_formula", "first"),
        ("inchikey", "count_distinct"), ("row_id", "count"),
    ])
    structures = structures.join(first, "normalized_smiles")
    structures = structures.rename_columns([
        {"inchikey_first": "inchikey", "inchikey14_first": "inchikey14",
         "molecular_formula_first": "molecular_formula", "inchikey_count_distinct": "n_inchikey_variants",
         "row_id_count": "n_spectra"}.get(c, c) for c in structures.column_names])

    # ---- 3. molecule table (keyed by scoring IK14) -------------------------------------------
    valid = spectra.filter(pc.is_valid(spectra["scoring_ik14"]))
    mol = valid.group_by("scoring_ik14", use_threads=False).aggregate([
        ("row_id", "count"),
        ("normalized_smiles", "count_distinct"),
        ("inchikey14", "count_distinct"),
        ("ingest_lib", "count_distinct"),
        ("ingest_lib", "distinct"),
        ("is_timstof", "sum"),
        ("adduct", "distinct"),
    ]).rename_columns(["scoring_ik14", "n_spectra", "n_source_smiles", "n_supplied_ik14",
                       "n_libs", "libs", "n_timstof_spectra", "adducts"])
    # representative SMILES = the source SMILES with the most spectra (ties: lexicographic)
    rep = structures.filter(pc.is_valid(structures["scoring_ik14"])).select(
        ["scoring_ik14", "normalized_smiles", "n_spectra", "exact_mass", "heavy_atom_composition", "molecular_formula"])
    rep_rows = sorted(rep.to_pylist(), key=lambda r: (r["scoring_ik14"], -r["n_spectra"], r["normalized_smiles"]))
    best = {}
    for r in rep_rows:
        best.setdefault(r["scoring_ik14"], r)
    keys = mol["scoring_ik14"].to_pylist()
    for col, name in [("normalized_smiles", "rep_smiles"), ("exact_mass", "rep_exact_mass"),
                      ("heavy_atom_composition", "heavy_atom_composition"), ("molecular_formula", "rep_formula")]:
        mol = mol.append_column(name, pa.array([best[k][col] for k in keys]))

    # ---- 4. write ---------------------------------------------------------------------------
    pq.write_table(spectra.drop_columns(["normalized_smiles", "inchikey", "molecular_formula"]),
                   os.path.join(args.out, f"spectra_meta{suffix}.parquet"), compression="zstd")
    pq.write_table(structures, os.path.join(args.out, f"structures{suffix}.parquet"), compression="zstd")
    pq.write_table(mol, os.path.join(args.out, f"molecules{suffix}.parquet"), compression="zstd")

    # ---- 5. summary --------------------------------------------------------------------------
    n_fail = sum(1 for k in ik14s if k is None)
    supplied = structures["inchikey14"].to_pylist()
    differs = sum(1 for a, b in zip(structures["scoring_ik14"].to_pylist(), supplied) if a is not None and a != b)
    lib_mols = Counter()
    for libs in mol["libs"].to_pylist():
        for l in libs:
            lib_mols[l] += 1
    tims_mask = pc.greater(mol["n_timstof_spectra"], 0)
    np_only = [l for l in mol["libs"].to_pylist() if "enveda-np-examples" in l]
    adduct_counts = Counter(spectra["adduct"].to_pylist())
    tims_adducts = Counter(spectra.filter(is_tims)["adduct"].to_pylist())
    dts_arr = np.array(dts)

    summary = {
        "n_spectra": spectra.num_rows,
        "n_distinct_source_smiles": len(uniq_smiles),
        "n_canonicalization_failures": n_fail,
        "n_distinct_supplied_ik14": len(set(supplied)),
        "n_distinct_scoring_ik14": mol.num_rows,
        "n_structures_scoring_ik14_differs_from_supplied_ik14": differs,
        "n_scoring_ik14_with_multiple_source_smiles": int(pc.sum(pc.greater(mol["n_source_smiles"], 1)).as_py() or 0),
        "n_scoring_ik14_with_multiple_supplied_ik14": int(pc.sum(pc.greater(mol["n_supplied_ik14"], 1)).as_py() or 0),
        "n_structures_with_multiple_inchikey_strings": int(pc.sum(pc.greater(structures["n_inchikey_variants"], 1)).as_py() or 0),
        "molecules_per_library": dict(lib_mols.most_common()),
        "n_molecules_with_timstof_spectra": int(pc.sum(tims_mask).as_py()),
        "n_molecules_in_multiple_libraries": int(pc.sum(pc.greater(mol["n_libs"], 1)).as_py()),
        "enveda_np_examples": {
            "n_molecules": len(np_only),
            "n_also_in_other_libraries": sum(1 for l in np_only if len(l) > 1),
        },
        "test_adduct_spectra_all": {a: adduct_counts.get(a, 0) for a in TEST_ADDUCTS},
        "test_adduct_spectra_timstof": {a: tims_adducts.get(a, 0) for a in TEST_ADDUCTS},
        "n_spectra_with_non_test_adduct": sum(v for a, v in adduct_counts.items() if a not in TEST_ADDUCTS),
        "canonicalization_seconds": {
            "wall_total": round(canon_wall, 1),
            "per_structure_median_ms": round(float(np.median(dts_arr)) * 1000, 3),
            "per_structure_p99_ms": round(float(np.percentile(dts_arr, 99)) * 1000, 2),
            "per_structure_max_s": round(float(dts_arr.max()), 2),
        },
    }
    manifest = {
        "script": "scripts/build_reference_index.py",
        "args": vars(args),
        "input": {
            "path": TRAIN,
            "size_bytes": os.path.getsize(TRAIN),
            "sha256": None if args.skip_hash else sha256_file(TRAIN),
            "row_groups_used": n_rg,
        },
        "versions": {
            "python": platform.python_version(),
            "rdkit": rdkit.__version__,
            "rdkit_expected": EXPECTED_RDKIT_VERSION,
            "pyarrow": pa.__version__,
            "numpy": np.__version__,
        },
        "timsTOF_definition": f"ingest_lib in {sorted(TIMSTOF_LIBS)} (the only libraries whose instrument_type is timsTOF)",
        "runtime_seconds": round(time.time() - t_start, 1),
        "summary": summary,
    }
    with open(os.path.join(args.out, f"reference_index_manifest{suffix}.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
