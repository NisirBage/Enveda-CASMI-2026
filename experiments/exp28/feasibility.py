"""exp28 feasibility (counts only, no outcomes): how many fresh COCONUT class-2 molecules remain after E10, family-disjoint from every
previous answer including E10's? Uses exp25's pool rules and cached proximity; reports counts and NP distribution only."""
import importlib.util, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
os.chdir(ROOT)
spec = importlib.util.spec_from_file_location("e25", "experiments/exp25/run.py"); e25 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e25)
import pyarrow.parquet as pq, math
folds = pq.read_table("data/processed/splits_v5/molecule_folds.parquet", columns=["scoring_ik14", "np_score", "mass"]).to_pydict()
nps, mass = dict(zip(folds["scoring_ik14"], folds["np_score"])), dict(zip(folds["scoring_ik14"], folds["mass"]))
used = set(pq.read_table("data/processed/splits_v5/query_molecules.parquet", columns=["scoring_ik14"])["scoring_ik14"].to_pylist())
e15 = json.load(open("experiments/exp15/populations.json")); used |= set(e15["A_np"]["answers"]) | set(e15["B_e180"]["answers"])
prev = {"T": json.load(open("experiments/exp16/tuning_set.json"))["answers"]}
for p in ("experiments/exp16b/sets.json", "experiments/exp18/sets.json", "experiments/exp20/sets.json", "experiments/exp22/sets.json", "experiments/exp25/sets.json"):
    for n, v in json.load(open(p)).items():
        if isinstance(v, dict) and "answers" in v:
            prev[n] = v["answers"]
prev_all = set().union(*map(set, prev.values()))
st = pq.read_table("data/interim/structures.parquet", columns=["scoring_ik14", "inchikey14"]).to_pydict()
iks = {}
for k, i in zip(st["scoring_ik14"], st["inchikey14"]): iks.setdefault(k, set()).add(i)
coco = set(pq.read_table(f"{e25.ASSETS}/coconut.parquet", columns=["fast_ik14"])["fast_ik14"].to_pylist())
sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14", "ingest_lib", "is_timstof", "adduct", "precursor_error_ppm"]).to_pydict()
rows_lib = {}
for r, k, l, t, a, e in zip(sm["row_id"], sm["scoring_ik14"], sm["ingest_lib"], sm["is_timstof"], sm["adduct"], sm["precursor_error_ppm"]):
    if (not t) and a in e25.TEST_ADDUCTS and not l.startswith("enveda") and (e is None or math.isnan(e) or abs(e) <= 20):
        rows_lib.setdefault(k, {}).setdefault(l, []).append(r)
base = sorted(k for k in rows_lib if k not in used and k not in prev_all and nps.get(k, -9) >= 0.0 and 157 <= mass.get(k, 0) <= 1159 and bool(iks.get(k, set()) & coco))
prox = e25.load_prox()
missing = [k for k in prev_all if k not in prox]
B = set(prev_all)
for k in prev_all:
    if k in prox: B |= {kk for kk, v in prox[k][0] if v >= 0.5}
cand = [k for k in base if k not in B]
# V3's fingerprint training rows: exp25 fp_block keys were blocked; anything else (incl. these candidates) may be in V3 training
blk = set(json.load(open("data/processed/exp25/fp_block.json"))["keys"])
out = {"pool_np0": len(base), "previous_answers": len(prev_all), "previous_without_proximity": len(missing), "fresh_family_disjoint": len(cand),
       "np_ge_0.5": sum(nps[k] >= 0.5 for k in cand), "np_ge_1": sum(nps[k] >= 1 for k in cand),
       "in_V3_fp_block": sum(k in blk for k in cand), "spectra_rows": sum(len([r for l in rows_lib[k].values() for r in l]) for k in cand)}
print(json.dumps(out, indent=2)); json.dump(out, open(os.path.join(HERE, "feasibility.json"), "w"), indent=2)
