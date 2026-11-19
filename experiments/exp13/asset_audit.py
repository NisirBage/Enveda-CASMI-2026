"""exp13: audit of the generated-candidate asset (data/processed/generated_v1). Audit only: nothing here feeds back into
the asset. Checks:
  - manifest hashes; parents = structure_map normalized_smiles, same order; status counts;
  - provenance integrity: CSR offsets, ord = 0..n-1 per parent, product ids in range, every product referenced;
  - reproduction: a random sample of parents re-generated directly with casmi.generate.edit_products (exp12 code) must equal
    the stored (rule, SMILES, mass, key) lists exactly, including order;
  - collisions (counted, not acted on): product key == its parent's key; same key under several SMILES; product key equals a
    training structure's InChIKey14; product key equals a validation answer's InChIKey14 (any splits_v5 query set).
Usage:  python experiments/exp13/asset_audit.py [--sample 3000]   -> experiments/exp13/asset_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
G = os.path.join(ROOT, "data/processed/generated_v1")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=3000)
    args = ap.parse_args()
    from casmi.generate import edit_products
    from casmi.generated import GeneratedAsset

    man = json.load(open(os.path.join(G, "gen_manifest.json")))
    out = {"hashes_match": all(sha(os.path.join(G, f)) == v["sha256"] for f, v in man["outputs"].items()), "counts": man["counts"]}
    smap = pq.read_table(os.path.join(ROOT, "data/processed/submission_bundle_v2/structure_map.parquet"),
                         columns=["normalized_smiles", "inchikey14"])
    par = pq.read_table(os.path.join(G, "gen_parents.parquet"))
    out["parents_equal_structure_map_in_order"] = par["smiles"].equals(smap["normalized_smiles"])
    prov = pq.read_table(os.path.join(G, "gen_provenance.parquet"))
    prod = pq.read_table(os.path.join(G, "gen_products.parquet"), columns=["product_id", "smiles", "fast_ik14", "mass"])
    n_par, n_prov, n_prod = par.num_rows, prov.num_rows, prod.num_rows
    start, n = par["prov_start"].to_numpy(), par["n_products"].to_numpy()
    pid = prov["parent_id"].to_numpy()
    ordv = prov["ord"].to_numpy()
    expected_ord = np.arange(n_prov) - np.repeat(start, n)
    out["provenance"] = {
        "rows": n_prov, "sum_n_products": int(n.sum()), "prov_id_is_0_to_n": bool(np.array_equal(prov["prov_id"].to_numpy(), np.arange(n_prov))),
        "parent_ids_match_csr": bool(np.array_equal(pid, np.repeat(np.arange(n_par), n))),
        "start_is_cumsum": bool(np.array_equal(start, np.concatenate([[0], np.cumsum(n)[:-1]]))),
        "ord_is_position": bool(np.array_equal(ordv, expected_ord)),
        "product_ids_in_range": bool(prov["product_id"].to_numpy().max() < n_prod),
        "every_product_referenced": int(np.unique(prov["product_id"].to_numpy()).size) == n_prod,
        "status_counts": {s: int(c) for s, c in zip(*np.unique(par["status"].to_numpy(zero_copy_only=False), return_counts=True))}}

    # reproduction of a random parent sample with the exp12 generator
    A = GeneratedAsset(G)
    rng = np.random.default_rng(20261116)
    idx = np.sort(rng.choice(n_par, min(args.sample, n_par), replace=False))
    smis = par["smiles"].take(pa.array(idx)).to_pylist()
    mism = []
    for s in smis:
        got = [(r, x, m, k) for r, x, m, k, _ in A.products_of(s)]
        if got != edit_products(s):
            mism.append(s)
    out["reproduction"] = {"parents_sampled": len(smis), "products_compared": int(n[idx].sum()), "mismatching_parents": len(mism),
                           "examples": mism[:5]}

    # collisions (audit only)
    keys = prod["fast_ik14"]
    parent_key = pa.array(smap["inchikey14"].to_pylist())
    prov_key = keys.take(prov["product_id"])
    prov_parent_key = parent_key.take(prov["parent_id"])
    train_keys = pa.array(sorted(set(smap["inchikey14"].to_pylist())))
    ans = set()
    for d in os.listdir(os.path.join(ROOT, "data/processed")):
        if d.startswith("splits_v"):
            p = os.path.join(ROOT, "data/processed", d, "query_molecules.parquet")
            if os.path.exists(p):
                ks = pq.read_table(p, columns=["scoring_ik14"])["scoring_ik14"].to_pylist()
                st = pq.read_table(os.path.join(ROOT, "data/interim/structures.parquet"), columns=["scoring_ik14", "inchikey14"]).to_pydict()
                kset = set(ks)
                ans |= {i for k, i in zip(st["scoring_ik14"], st["inchikey14"]) if k in kset}
    in_train = pc.is_in(keys, value_set=train_keys)
    out["collisions"] = {
        "provenance_rows_product_key_equals_parent_key": int(pc.sum(pc.equal(prov_key, prov_parent_key)).as_py() or 0),
        "unique_product_smiles": n_prod, "unique_product_keys": pc.count_distinct(keys).as_py(),
        "provenance_rows_minus_unique_products": n_prov - n_prod,
        "products_equal_to_a_training_structure_key": int(pc.sum(in_train).as_py() or 0),
        "products_equal_to_a_validation_answer_key": int(pc.sum(pc.is_in(keys, value_set=pa.array(sorted(ans)))).as_py() or 0),
        "note": "Training/answer collisions are expected (an edit of one training structure can be another). They are legitimate "
                "under exp12's rules: at query time a product already present as a training or COCONUT candidate is dropped "
                "(exclude_fast), and validation answers are masked from the reference, so their own spectra never seed generation."}
    mass = prod["mass"].to_numpy()
    out["products_mass"] = {"finite": bool(np.all(np.isfinite(mass))), "min": float(mass.min()), "max": float(mass.max())}
    out["ok"] = (out["hashes_match"] and out["parents_equal_structure_map_in_order"] and all(
        v for k, v in out["provenance"].items() if isinstance(v, bool)) and out["reproduction"]["mismatching_parents"] == 0
        and out["collisions"]["provenance_rows_product_key_equals_parent_key"] == 0 and out["products_mass"]["finite"])
    json.dump(out, open(os.path.join(HERE, "asset_audit.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
