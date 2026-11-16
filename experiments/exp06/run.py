"""exp06: PubChemLite coverage of COCONUT's class-2 gap. See config.json (pre-registered). No RDKit needed.

Run from the project root:  python experiments/exp06/run.py
Writes experiments/exp06/{results.json, run.log}.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from bisect import bisect_left, bisect_right

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
CFG = json.load(open(os.path.join(HERE, "config.json")))


def main() -> None:
    from casmi.splits import load_query_set

    t0 = time.time()
    path = CFG["source"]["file"]
    md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
    assert md5 == CFG["source"]["md5"], f"MD5 mismatch: {md5}"
    csv.field_size_limit(1 << 26)
    pcl_fb, pcl_mass = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                pcl_mass.append(float(row["MonoisotopicMass"]))
                pcl_fb.append(row["FirstBlock"])
            except (TypeError, ValueError):
                continue
    pcl_set = set(pcl_fb)
    o = np.argsort(pcl_mass, kind="stable")
    pm = [pcl_mass[i] for i in o]
    pf = [pcl_fb[i] for i in o]
    print(f"[{time.time()-t0:5.1f}s] PubChemLite: {len(pcl_fb):,} rows, {len(pcl_set):,} first blocks", flush=True)

    co = pq.read_table("data/processed/submission_bundle_v2/coconut.parquet", columns=["fast_ik14", "exact_mass"])
    cm, cf = co["exact_mass"].to_numpy().tolist(), co["fast_ik14"].to_pylist()
    coco_set = set(cf)

    f = pq.read_table("data/processed/splits_v4/molecule_folds.parquet", columns=["scoring_ik14", "np_score", "mass"]).to_pydict()
    m = pq.read_table("data/interim/molecules.parquet", columns=["scoring_ik14", "libs"]).to_pydict()
    libs = dict(zip(m["scoring_ik14"], m["libs"]))
    st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
    ik: dict[str, set] = {}
    for k, i in zip(st["scoring_ik14"], st["inchikey14"]):
        ik.setdefault(k, set()).add(i)
    in_coco = lambda k: k in coco_set or bool(ik[k] & coco_set)
    in_pcl = lambda k: k in pcl_set or bool(ik[k] & pcl_set)

    mols = []
    for k, nps, mass in zip(f["scoring_ik14"], f["np_score"], f["mass"]):
        L = libs[k]
        mols.append({"k": k, "np": nps, "mass": mass, "public": all(l not in ("enveda-180", "enveda-np-examples") for l in L),
                     "enveda_only": all(l in ("enveda-180", "enveda-np-examples") for l in L), "nlib": len(L)})
    inr = lambda d: 157 <= d["mass"] <= 1159
    sets = {
        "rare_gap": [d for d in mols if inr(d) and d["public"] and d["nlib"] == 1 and d["np"] >= 1.0 and not in_coco(d["k"])],
        "np_gap": [d for d in mols if inr(d) and d["public"] and d["np"] >= 1.0 and not in_coco(d["k"])],
        "np_gap_2": [d for d in mols if inr(d) and d["public"] and d["np"] >= 2.0 and not in_coco(d["k"])],
        "public_np_ge1_all": [d for d in mols if inr(d) and d["public"] and d["np"] >= 1.0],
        "enveda_only_druglike": [d for d in mols if inr(d) and d["enveda_only"]],
    }
    res = {"config": CFG, "md5_verified": md5, "pubchemlite_rows": len(pcl_fb), "pubchemlite_first_blocks": len(pcl_set),
           "pubchemlite_first_blocks_not_in_coconut": len(pcl_set - coco_set), "coverage": {}}
    for name, s in sets.items():
        n = len(s)
        res["coverage"][name] = {"n": n,
                                 "in_pubchemlite": round(sum(in_pcl(d["k"]) for d in s) / n, 4) if n else None,
                                 "in_coconut": round(sum(in_coco(d["k"]) for d in s) / n, 4) if n else None,
                                 "in_either": round(sum(in_pcl(d["k"]) or in_coco(d["k"]) for d in s) / n, 4) if n else None}
        print(f"  {name:22s} {res['coverage'][name]}", flush=True)
    for qn in ("rare_np_class2", "np_class2"):
        ks = load_query_set(qn, "v4").molecules["scoring_ik14"].to_pylist()
        res["coverage"][qn] = {"n": len(ks), "in_pubchemlite": round(sum(map(in_pcl, ks)) / len(ks), 4),
                               "in_coconut": round(sum(map(in_coco, ks)) / len(ks), 4),
                               "in_either": round(sum(in_pcl(k) or in_coco(k) for k in ks) / len(ks), 4)}
        print(f"  {qn:22s} {res['coverage'][qn]}", flush=True)

    # pool sizes at 10 ppm around rare_gap molecules' masses
    pc_n, co_n, un_n = [], [], []
    for d in sets["rare_gap"]:
        lo, hi = d["mass"] * (1 - 1e-5), d["mass"] * (1 + 1e-5)
        a = set(pf[bisect_left(pm, lo):bisect_right(pm, hi)])
        b = set(cf[bisect_left(cm, lo):bisect_right(cm, hi)])
        pc_n.append(len(a)); co_n.append(len(b)); un_n.append(len(a | b))
    q = lambda v: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": int(np.max(v))}
    res["pool_10ppm_rare_gap"] = {"pubchemlite": q(pc_n), "coconut": q(co_n), "union": q(un_n),
                                  "union_over_coconut_median_ratio": float(np.median(np.array(un_n) / np.maximum(co_n, 1)))}
    print("  pool @10 ppm:", json.dumps(res["pool_10ppm_rare_gap"]), flush=True)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
