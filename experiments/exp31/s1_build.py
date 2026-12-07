"""exp31 S1 (local part): E11 answers and query rows, extended leakage block, training rows for V3b / C1b, Rachel configs.
No model, candidate, rank or score is computed. Outcome-free.

  .venv/Scripts/python experiments/exp31/s1_build.py
-> experiments/exp31/sets.json, data/processed/exp31/{fp_block.json, hpc_rows/*, s1_summary.json}, hpc/configs/exp31_V3b.json
E11 = exp28's 304 fresh family-disjoint molecules, rebuilt with the same rules (exp25 pool, NP >= 0, every previous answer and its
Tanimoto >= 0.5 relatives excluded, E10 included). Query rows: up to 16 per molecule, hash order (as E10).
Block = exp25's fp_block keys + E11 answers + their Tanimoto >= 0.5 relatives; class-1 rows unchanged. Rows exported as exp25 stage_export.
"""
import hashlib, importlib.util, json, math, os, pickle, sys
import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
os.chdir(ROOT); sys.path.insert(0, "src")
spec = importlib.util.spec_from_file_location("e25", "experiments/exp25/run.py"); e25 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e25)
from casmi.pipeline2 import _POP, _fp_matrix

SEED, h = e25.SEED, e25.h
OUT = "data/processed/exp31"; os.makedirs(OUT, exist_ok=True)
log = lambda m: print(m, flush=True)

# ---- E11 (exp28 rules) ----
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
del sm
base = sorted(k for k in rows_lib if k not in used and k not in prev_all and nps.get(k, -9) >= 0.0 and 157 <= mass.get(k, 0) <= 1159 and bool(iks.get(k, set()) & coco))
prox = e25.load_prox()
B = set(prev_all)
for k in prev_all:
    if k in prox: B |= {kk for kk, v in prox[k][0] if v >= 0.5}
e11 = sorted(k for k in base if k not in B)
exp28 = json.load(open("experiments/exp28/feasibility.json"))
assert len(e11) == exp28["fresh_family_disjoint"], (len(e11), exp28["fresh_family_disjoint"])
qrows = sorted(r for k in e11 for r in sorted([r for l in rows_lib[k].values() for r in l], key=lambda r: h(f"{SEED}:exp31_e11_rows:{r}"))[:16])
log(f"E11 molecules {len(e11)}, query rows {len(qrows)}")

# ---- relatives (exp25 definition: max Tanimoto over the structure map's rows of a key, threshold 0.5) ----
smap = pq.read_table(f"{e25.ASSETS}/structure_map.parquet", columns=["scoring_ik14", "fp"])
s_key = smap["scoring_ik14"].to_pylist(); fp = _fp_matrix(smap["fp"]); nbits = _POP[fp].sum(axis=1).astype(np.float64)
keys_u, code = np.unique(np.array(s_key, dtype=object), return_inverse=True)
rows_of = {}
for i, k in enumerate(s_key): rows_of.setdefault(k, []).append(i)
fam = set(e11); new_prox = 0
for k in e11:
    if k not in prox:
        best = np.zeros(len(s_key))
        for i in rows_of.get(k, []):
            a = fp[i]; inter = _POP[np.bitwise_and(fp, a)].sum(axis=1).astype(np.float64)
            best = np.maximum(best, inter / np.maximum(nbits + float(_POP[a].sum()) - inter, 1))
        pk = np.zeros(len(keys_u)); np.maximum.at(pk, code, best); pk[np.searchsorted(keys_u, k)] = -1.0
        sel = np.flatnonzero(pk >= 0.45); prox[k] = (list(zip(keys_u[sel].tolist(), pk[sel].tolist())), float(np.max(pk))); new_prox += 1
    fam |= {kk for kk, v in prox[k][0] if v >= 0.5}
pickle.dump({k: prox[k] for k in e11}, open(f"{OUT}/proximity_e11.pkl", "wb"))
blk25 = json.load(open("data/processed/exp25/fp_block.json"))
bkeys = set(blk25["keys"]) | fam
json.dump({"keys": sorted(bkeys), "rows": blk25["rows"]}, open(f"{OUT}/fp_block.json", "w"))
log(f"E11 family keys {len(fam)} (proximity computed for {new_prox}); block keys {len(blk25['keys'])} -> {len(bkeys)}")
json.dump({"E11": {"answers": e11, "query_rows": qrows, "np05_answers": sorted(k for k in e11 if nps.get(k, -9) >= 0.5)}},
          open(os.path.join(HERE, "sets.json"), "w"))

# ---- rows (exp25 stage_export with the new block) ----
off = np.load(f"{e25.C22}/store_off.npy"); label = np.load(f"{e25.C22}/store_label.npy")
keys = pq.read_table("data/interim/spectra_meta.parquet", columns=["scoring_ik14"])["scoring_ik14"].to_pylist()
n = off[1:] - off[:-1]; ok = (label >= 0) & (n > 0); ok[np.array(blk25["rows"], np.int64)] = False
ok &= np.array([k not in bkeys for k in keys])
by_key = {}
for r in np.flatnonzero(ok): by_key.setdefault(keys[r], []).append(int(r))
tr, va = [], []
for k, rs in by_key.items():
    rs = sorted(rs, key=lambda r: h(f"{SEED}:exp22_cap:{r}"))[:32]
    (va if h(f"{SEED}:exp22_val:{k}") % 50 == 0 else tr).extend(rs)
tr, va = np.array(sorted(tr), np.int64), np.array(sorted(va), np.int64)
d = f"{OUT}/hpc_rows"; os.makedirs(d, exist_ok=True)
np.save(f"{d}/train_rows.npy", tr); np.save(f"{d}/monitor_rows.npy", va)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
info = {"eligible_spectra": int(ok.sum()), "molecules": len(by_key), "train_spectra": int(len(tr)), "monitor_spectra": int(len(va)),
        "blocked_keys": len(bkeys), "blocked_rows": len(blk25["rows"]), "train_rows_sha256": sha(f"{d}/train_rows.npy"), "monitor_rows_sha256": sha(f"{d}/monitor_rows.npy")}
json.dump(info, open(f"{d}/rows_info.json", "w"), indent=2)
qset = set(qrows); trset = set(tr.tolist()) | set(va.tolist())
check = {"E11_query_rows_in_training_rows": len(qset & trset), "E11_answers_with_training_rows": sum(k in by_key for k in e11)}
assert check["E11_query_rows_in_training_rows"] == 0 and check["E11_answers_with_training_rows"] == 0

v3 = json.load(open("hpc/configs/exp25_V3_deep.json"))
v3b = {**v3, "name": "exp31_V3b", "experiment": "exp31", "rows_dir": "exp31_rows"}
json.dump(v3b, open("hpc/configs/exp31_V3b.json", "w"), indent=2)
summary = {"E11": {"molecules": len(e11), "query_rows": len(qrows), "np05": sum(nps.get(k, -9) >= 0.5 for k in e11)},
           "family_keys": len(fam), "block_keys": len(bkeys), "rows": info, "leak_check": check,
           "exp25_rows": json.load(open("data/processed/exp25/hpc_rows/rows_info.json"))}
json.dump(summary, open(f"{OUT}/s1_summary.json", "w"), indent=2)
log(json.dumps(summary, indent=1))
