"""exp11 post-hoc sensitivity (added after seeing results; does NOT change the pre-registered verdict).

The C3 population is 91% GNPS. To check external validity, apply the same structural measures to np_class2: Enveda's own
natural-product examples (the test domain) with every spectrum of the molecule removed from the reference, so the
neighbours are what a generator would start from on a test-like molecule. Writes experiments/exp11/posthoc_np_class2.json.
"""
import json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src")); sys.path.insert(0, os.path.join(HERE, "..", "exp05"))
from multiprocessing import Pool
import importlib.util
# loaded at module level (and registered) so spawned workers can unpickle exp11's _measure
_spec = importlib.util.spec_from_file_location("exp11run", os.path.join(HERE, "run.py"))
m11 = importlib.util.module_from_spec(_spec); sys.modules["exp11run"] = m11; _spec.loader.exec_module(m11)

if __name__ == "__main__":
    from casmi.pipeline2 import Config, merge, score_candidates
    from casmi.splits import load_query_set
    from run import query_table  # exp05 helper
    qs = load_query_set("np_class2", "v5")
    cpath = "data/processed/exp11/scored_np_class2.pkl"
    if os.path.exists(cpath):
        sc = pickle.load(open(cpath, "rb"))
    else:
        q = qs.queries
        rid = np.array(sorted(q["row_id"].to_pylist()), dtype=np.int64)
        test = query_table(rid, dict(zip(q["row_id"].to_pylist(), q["scoring_ik14"].to_pylist())))
        sc = score_candidates(test, "data/raw/train.parquet", "data/processed/submission_bundle_v2", Config(), reference_row_mask=qs.reference_mask)
        pickle.dump(sc, open(cpath, "wb"))
    old = pickle.load(open("data/processed/exp10/scored_np_class2.pkl", "rb"))
    regression = merge(old, 1.5) == merge(sc, 1.5)
    ans = qs.answers
    mids = sorted(sc)
    with Pool(6) as pool:
        meas = pool.map(m11._measure, [(ans[k], [x[1] for x in sc[k]["nb_struct"]]) for k in mids], chunksize=4)
    r = [(k, x) for k, x in zip(mids, meas) if x]
    e = np.array([x["edit_min"] for _, x in r])
    small = [x for _, x in r if x["edit_min"] <= 4]
    out = {"regression_sub002_identical": regression, "n": len(r),
           "tanimoto_max_median": float(np.median([x["tanimoto_max"] for _, x in r])),
           "tanimoto_max_ge_0.7": round(float(np.mean([x["tanimoto_max"] >= 0.7 for _, x in r])), 4),
           "edit_min_quantiles_25_50_75": [float(q) for q in np.percentile(e, [25, 50, 75])],
           "share_edit_le_2": round(float(np.mean(e <= 2)), 4), "share_edit_le_4": round(float(np.mean(e <= 4)), 4),
           "share_edit_le_8": round(float(np.mean(e <= 8)), 4),
           "share_substructure_relation": round(float(np.mean([x["substructure"] for _, x in r])), 4),
           "share_small_edit_with_listed_transform": round(sum(bool(x["transforms"]) for x in small) / len(r), 4),
           "molecules_with_mcs_timeouts": sum(1 for _, x in r if x["edit_timeouts"])}
    json.dump(out, open(os.path.join(HERE, "posthoc_np_class2.json"), "w"), indent=2)
    print(json.dumps(out, indent=1))
