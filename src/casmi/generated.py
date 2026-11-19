"""sub004 inference: exp12's single-edit candidates read from the precomputed asset (numpy + pyarrow only; no RDKit).

Asset: scripts/build_generated_asset.py (gen_parents / gen_provenance / gen_products). For each query molecule this
reproduces experiments/exp12/run.py exactly:
  1. walk the top-10 neighbours in rank order (pipeline2 `nb_struct`), and each neighbour's products in generation order;
  2. keep a product if |mass - m| / m * 1e6 <= 10 (m = estimated neutral mass), its fast key is not yet seen, and it is not
     already a training or COCONUT candidate (`exclude_fast`);
  3. score s2 = dot(w, Tanimoto(product, neighbours)) / sum(w), computed per candidate with the same numpy operations;
  4. return pipeline2.merge's `external` format: (fast_ik14, smiles, s2, ppm, 0.0).
A neighbour SMILES that is not a parent in the asset raises KeyError: no fallback to a global mass search.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pyarrow.parquet as pq

from casmi.pipeline2 import _POP, _fp_matrix


class GeneratedAsset:
    def __init__(self, directory: str):
        par = pq.read_table(os.path.join(directory, "gen_parents.parquet"), columns=["smiles", "n_products", "prov_start"])
        self.parent_id = {s: i for i, s in enumerate(par["smiles"].to_pylist())}
        self.n_products = par["n_products"].to_numpy()
        self.prov_start = par["prov_start"].to_numpy()
        prov = pq.read_table(os.path.join(directory, "gen_provenance.parquet"), columns=["rule_id", "product_id"])
        self.prov_product = prov["product_id"].to_numpy()
        self.prov_rule = prov["rule_id"].to_numpy()
        prod = pq.read_table(os.path.join(directory, "gen_products.parquet"), columns=["product_id", "smiles", "fast_ik14", "mass", "fp"])
        pid = prod["product_id"].to_numpy()
        if not np.array_equal(pid, np.arange(len(pid))):
            raise ValueError("gen_products.parquet must be ordered by product_id 0..n-1")
        for c in prod.column_names:
            if prod[c].null_count:
                raise ValueError(f"gen_products.parquet: nulls in {c!r}")
        self.smiles = prod["smiles"].combine_chunks()
        self.key = prod["fast_ik14"].combine_chunks()
        self.mass = prod["mass"].to_numpy()
        self.fp = _fp_matrix(prod["fp"])
        import json
        self.rules = [r["name"] for r in json.load(open(os.path.join(directory, "gen_rules.json")))["rules"]]

    def products_of(self, parent_smiles: str):
        """[(rule, smiles, mass, fast_ik14, product_id)] in generation order (exp12's edit_products order)."""
        i = self.parent_id[parent_smiles]  # KeyError if absent: never silently empty
        a = int(self.prov_start[i])
        b = a + int(self.n_products[i])
        ids = self.prov_product[a:b]
        smi = self.smiles.take(ids).to_pylist()
        key = self.key.take(ids).to_pylist()
        return [(self.rules[r], s, float(self.mass[p]), k, int(p))
                for r, s, k, p in zip(self.prov_rule[a:b].tolist(), smi, key, ids.tolist())]


def generated_candidates(scored: dict, asset: GeneratedAsset, ppm_window: float = 10.0) -> dict:
    """{mid: [(fast_ik14, smiles, ppm, rule, product_id, neighbour_rank)]}: exp12's per-molecule candidate walk."""
    out = {}
    for mid, d in scored.items():
        m = d["mass"]
        seen, lst = set(), []
        if math.isfinite(m):
            for rank, (_, s) in enumerate(d["nb_struct"], 1):
                for rule, smi, mass, key, pid in asset.products_of(s):
                    if abs(mass - m) / m * 1e6 <= ppm_window and key not in seen and key not in d["exclude_fast"]:
                        seen.add(key)
                        lst.append((key, smi, abs(mass - m) / m * 1e6, rule, pid, rank))
        out[mid] = lst
    return out


def score_generated(scored: dict, cands: dict, asset: GeneratedAsset) -> dict:
    """pipeline2.merge `external` entries {mid: [(fast_ik14, smiles, s2, ppm, 0.0)]}, s2 computed exactly as exp12."""
    out = {}
    for mid, d in scored.items():
        top_fp, w = d["nb"]
        lst = []
        for key, smi, ppm, rule, pid, rank in cands[mid]:
            f = asset.fp[pid]
            if len(w) and w.sum() > 0:
                inter = _POP[np.bitwise_and(f[None, :], top_fp)].sum(axis=1).astype(np.float64)
                den = float(_POP[f].sum()) + _POP[top_fp].sum(axis=1) - inter
                s2 = float(np.dot(w, np.where(den > 0, inter / np.maximum(den, 1), 0.0)) / w.sum())
            else:
                s2 = 0.0
            lst.append((key, smi, s2, ppm, 0.0))
        out[mid] = lst
    return out
