"""Offline build of the sub004 generated-candidate asset (exp12 single-edit products of every training structure).

Parents: every normalized_smiles in submission_bundle_v2/structure_map.parquet (all structures pipeline2 can return as a
spectral neighbour; built from train.parquet only), in file order. For each parent, casmi.generate.edit_products (the exp12
code, unchanged) is called once; its output order is kept. Nothing from validation answers, reference keys or test
structures is read.

Outputs in data/processed/generated_v1/ (written to .tmp names, renamed at the end):
  gen_parents.parquet     parent_id, smiles, structure_map_row, status (ok | no_products | parse_failure), n_products, prov_start
  gen_provenance.parquet  prov_id, parent_id, ord (position in edit_products output), rule_id, product_id   (sorted by parent, ord)
  gen_products.parquet    product_id, smiles, fast_ik14, mass (RDKit ExactMolWt, monoisotopic, Da, float64), fp (Morgan r2 2048, 256 B)
  gen_rules.json          rule_id -> name, SMARTS (casmi.generate.RULES order)
  gen_manifest.json       versions, input/output sha256, counts per stage, runtime
A parent's products are provenance rows prov_start .. prov_start + n_products - 1. Products are stored once per distinct
SMILES (product_id in first-seen order); the same SMILES from several parents gets one product row and several provenance rows.

Usage:  python scripts/build_generated_asset.py [--workers 6] [--limit N] [--batch 5000]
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
SMAP = "data/processed/submission_bundle_v2/structure_map.parquet"


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def _gen(smi: str):
    from rdkit import Chem, RDLogger
    from casmi.generate import edit_products
    RDLogger.DisableLog("rdApp.*")
    if Chem.MolFromSmiles(smi) is None:
        return "parse_failure", []
    p = edit_products(smi)
    return ("ok" if p else "no_products"), p


def _fp(smi: str) -> bytes:
    from casmi.fingerprints import morgan_fp_bytes
    return morgan_fp_bytes(smi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="first N parents only (smoke test; separate output dir)")
    ap.add_argument("--batch", type=int, default=5000)
    ap.add_argument("--smap", default=SMAP, help="parent structure map (tests use a tiny one)")
    ap.add_argument("--out", default=None, help="output directory (default data/processed/generated_v1)")
    args = ap.parse_args()
    import rdkit
    from casmi.generate import RULES
    from casmi.identity import EXPECTED_RDKIT_VERSION  # noqa: F401  (fails on a wrong RDKit)

    out = args.out or ("data/processed/generated_v1" + (f"_smoke{args.limit}" if args.limit else ""))
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}", flush=True)
    rule_names = list(RULES)
    rule_id = {r: i for i, r in enumerate(rule_names)}
    json.dump({"rules": [{"rule_id": i, "name": r, "smarts": RULES[r]} for i, r in enumerate(rule_names)]},
              open(os.path.join(tmp, "gen_rules.json"), "w"), indent=2)

    parents = pq.read_table(args.smap, columns=["normalized_smiles"])["normalized_smiles"].to_pylist()
    if args.limit:
        parents = parents[: args.limit]
    log(f"{len(parents):,} parents from {args.smap}")

    prod_id: dict[str, int] = {}
    p_status, p_n, p_start = [], [], []
    prov_w = pq.ParquetWriter(os.path.join(tmp, "prov.parquet"), pa.schema([
        ("prov_id", pa.int64()), ("parent_id", pa.int32()), ("ord", pa.int16()), ("rule_id", pa.int8()), ("product_id", pa.int32())]),
        compression="zstd")
    newp_w = pq.ParquetWriter(os.path.join(tmp, "products_nofp.parquet"), pa.schema([
        ("product_id", pa.int32()), ("smiles", pa.string()), ("fast_ik14", pa.string()), ("mass", pa.float64())]), compression="zstd")
    n_prov = 0
    counts = {"ok": 0, "no_products": 0, "parse_failure": 0}
    key_smiles: dict[str, str] = {}
    multi_smiles_keys = 0
    with Pool(args.workers) as pool:
        for b0 in range(0, len(parents), args.batch):
            batch = parents[b0: b0 + args.batch]
            res = pool.map(_gen, batch, chunksize=16)  # map preserves order: deterministic ids
            pv = {"prov_id": [], "parent_id": [], "ord": [], "rule_id": [], "product_id": []}
            nw = {"product_id": [], "smiles": [], "fast_ik14": [], "mass": []}
            for j, (status, prods) in enumerate(res):
                pid = b0 + j
                counts[status] += 1
                p_status.append(status)
                p_n.append(len(prods))
                p_start.append(n_prov)
                for o, (rule, smi, mass, key) in enumerate(prods):
                    q = prod_id.get(smi)
                    if q is None:
                        q = prod_id[smi] = len(prod_id)
                        nw["product_id"].append(q)
                        nw["smiles"].append(smi)
                        nw["fast_ik14"].append(key)
                        nw["mass"].append(mass)
                        old = key_smiles.setdefault(key, smi)
                        if old != smi:
                            multi_smiles_keys += 1
                    pv["prov_id"].append(n_prov)
                    pv["parent_id"].append(pid)
                    pv["ord"].append(o)
                    pv["rule_id"].append(rule_id[rule])
                    pv["product_id"].append(q)
                    n_prov += 1
            prov_w.write_table(pa.table(pv, schema=prov_w.schema))
            if nw["product_id"]:
                newp_w.write_table(pa.table(nw, schema=newp_w.schema))
            log(f"parents {min(b0 + args.batch, len(parents)):,}/{len(parents):,}: provenance {n_prov:,}, products {len(prod_id):,}")
    prov_w.close()
    newp_w.close()
    del key_smiles

    pq.write_table(pa.table({
        "parent_id": pa.array(np.arange(len(parents), dtype=np.int32)), "smiles": parents,
        "structure_map_row": pa.array(np.arange(len(parents), dtype=np.int32)), "status": p_status,
        "n_products": pa.array(np.array(p_n, dtype=np.int32)), "prov_start": pa.array(np.array(p_start, dtype=np.int64))}),
        os.path.join(tmp, "gen_parents.parquet"), compression="zstd")
    os.replace(os.path.join(tmp, "prov.parquet"), os.path.join(tmp, "gen_provenance.parquet"))

    # fingerprints, streamed per row group of the product table
    pf = pq.ParquetFile(os.path.join(tmp, "products_nofp.parquet"))
    schema = pf.schema_arrow.append(pa.field("fp", pa.binary(256)))
    n_zero = 0
    with pq.ParquetWriter(os.path.join(tmp, "gen_products.parquet"), schema, compression="zstd") as w, Pool(args.workers) as pool:
        done = 0
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg)
            raw = pool.map(_fp, t["smiles"].to_pylist(), chunksize=512)
            n_zero += sum(1 for r in raw if not any(r))
            w.write_table(t.append_column("fp", pa.array(raw, pa.binary(256))))
            done += t.num_rows
            if rg % 10 == 0:
                log(f"fingerprints {done:,}/{len(prod_id):,}")
    pf.close()  # release the Windows file handle before deleting
    del pf
    os.remove(os.path.join(tmp, "products_nofp.parquet"))

    files = ["gen_parents.parquet", "gen_provenance.parquet", "gen_products.parquet", "gen_rules.json"]
    manifest = {
        "script": "scripts/build_generated_asset.py",
        "reference": "exp12 (commit 4a00af4): casmi.generate.edit_products, unchanged",
        "inputs": {"structure_map": args.smap, "structure_map_sha256": sha(args.smap), "generate_py_sha256": sha("src/casmi/generate.py"),
                   "fingerprints_py_sha256": sha("src/casmi/fingerprints.py")},
        "counts": {"parents": len(parents), "parent_status": counts, "provenance_rows": n_prov, "unique_product_smiles": len(prod_id),
                   "product_keys_with_more_than_one_smiles": multi_smiles_keys, "zero_fingerprints": n_zero,
                   "products_per_parent_mean": round(n_prov / max(len(parents), 1), 3)},
        "conventions": {"mass": "RDKit Descriptors.ExactMolWt of the sanitized product, monoisotopic, Da, float64",
                        "fast_ik14": "standard InChIKey first block of the product (stereo removed from the parent first)",
                        "product_identity": "product SMILES string exactly as edit_products returns it",
                        "order": "provenance ord = position in edit_products output; parents in structure_map order"},
        "versions": {"python": platform.python_version(), "rdkit": rdkit.__version__, "pyarrow": pa.__version__, "numpy": np.__version__},
        "runtime_seconds": None, "outputs": {},
    }
    manifest["outputs"] = {f: {"sha256": sha(os.path.join(tmp, f)), "bytes": os.path.getsize(os.path.join(tmp, f))} for f in files}
    manifest["runtime_seconds"] = round(time.time() - t0, 1)
    json.dump(manifest, open(os.path.join(tmp, "gen_manifest.json"), "w"), indent=2)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    log(json.dumps(manifest["counts"]))
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
