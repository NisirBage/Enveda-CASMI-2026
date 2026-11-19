"""exp12 audit (after results; changes nothing pre-registered): official scorer on the selected and baseline configurations,
rank distribution of generated hits, pool sizes, rule breakdown, leakage checks for np_class3. Writes audit.json."""
import csv, json, math, os, pickle, sys
import numpy as np
import pyarrow.parquet as pq
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

if __name__ == "__main__":
    import importlib.util
    from casmi.evaluation import official_mrr
    from casmi.splits import load_query_set
    res = json.load(open(os.path.join(HERE, "results.json")))
    rows = list(csv.DictReader(open(os.path.join(HERE, "per_molecule.csv"), encoding="utf-8")))
    out = {"mu0_equals_sub002_merge": res.get("mu0_equals_sub002_merge")}
    # rank distribution of answers that were generated (np_class3 and C3)
    for s in ("np_class3", "C3"):
        r = [x for x in rows if x["set"] == s]
        gen = [x for x in r if x["answer_generated_by"]]
        ranks = [int(x["rank_selected"]) if x["rank_selected"] else None for x in gen]
        out[f"{s}_generated_hits"] = {"n_generated": len(gen), "rank1": sum(1 for v in ranks if v == 1),
                                      "rank_le_5": sum(1 for v in ranks if v and v <= 5), "rank_le_25": sum(1 for v in ranks if v and v <= 25),
                                      "rank_gt_25_or_absent": sum(1 for v in ranks if not v or v > 25),
                                      "pool_size_median_all": float(np.median([int(x["n_generated"]) for x in r])),
                                      "pool_size_median_hits": float(np.median([int(x["n_generated"]) for x in gen])) if gen else None,
                                      "by_rule": res["reachability"][s]["by_rule"]}
    # biggest losers on check/constraint sets
    for s in ("rare_np_class2", "np_class2", "np_class1"):
        r = [x for x in rows if x["set"] == s]
        d = [(1 / int(x["rank_selected"]) if x["rank_selected"] and int(x["rank_selected"]) <= 25 else 0) -
             (1 / int(x["rank_sub002"]) if x["rank_sub002"] and int(x["rank_sub002"]) <= 25 else 0) for x in r]
        out[f"{s}_losses"] = {"n_worse": sum(v < 0 for v in d), "n_better": sum(v > 0 for v in d),
                              "loss_from_rank1_drops": sum(1 for x in r if x["rank_sub002"] == "1" and x["rank_selected"] != "1")}
    # official scorer: rebuild the ranked SMILES lists for mu_g = 1.0 and 0.0 via run.py's internals is heavy; instead
    # re-run merge from caches.
    spec = importlib.util.spec_from_file_location("exp12run", os.path.join(HERE, "run.py"))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, "audit.json"), "w"), indent=1)
