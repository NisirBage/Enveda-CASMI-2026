"""exp35 S1 (local part): leakage block extended by exp20's PubChem-only sets (E5, TRPa, TRPb) for V3c / C1c, training rows, Rachel configs.
No model, candidate, rank or score is computed. Outcome-free.

  .venv/Scripts/python experiments/exp35/s1_build.py
-> data/processed/exp35/{fp_block.json, hpc_rows/*, s1_summary.json}, hpc/configs/exp35_V3c.json
Block = exp31's fp_block keys (exp25 block + E11 families) + E5/TRPa/TRPb answers + their Tanimoto >= 0.5 relatives; class-1 rows unchanged.
Rows exported as exp25 stage_export / exp31 s1_build.
"""
import hashlib, importlib.util, json, math, os, pickle, sys
import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
os.chdir(ROOT); sys.path.insert(0, "src")
spec = importlib.util.spec_from_file_location("e25", "experiments/exp25/run.py"); e25 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e25)
from casmi.pipeline2 import _POP, _fp_matrix

SEED, h = e25.SEED, e25.h
OUT = "data/processed/exp35"; os.makedirs(OUT, exist_ok=True)
log = lambda m: print(m, flush=True)

s20 = json.load(open("experiments/exp20/sets.json"))
pc_sets = {n: s20[n] for n in ("E5", "TRPa", "TRPb")}
targets = sorted(set().union(*[set(v["answers"]) for v in pc_sets.values()]))
qrows = sorted(set().union(*[set(v["query_rows"]) for v in pc_sets.values()]))
prox = e25.load_prox()
log(f"E5/TRPa/TRPb answers {len(targets)}, query rows {len(qrows)}")

# ---- relatives (exp25 definition: max Tanimoto over the structure map's rows of a key, threshold 0.5) ----
smap = pq.read_table(f"{e25.ASSETS}/structure_map.parquet", columns=["scoring_ik14", "fp"])
s_key = smap["scoring_ik14"].to_pylist(); fp = _fp_matrix(smap["fp"]); nbits = _POP[fp].sum(axis=1).astype(np.float64)
keys_u, code = np.unique(np.array(s_key, dtype=object), return_inverse=True)
rows_of = {}
for i, k in enumerate(s_key): rows_of.setdefault(k, []).append(i)
fam = set(targets); new_prox = 0
for k in targets:
    if k not in prox:
        best = np.zeros(len(s_key))
        for i in rows_of.get(k, []):
            a = fp[i]; inter = _POP[np.bitwise_and(fp, a)].sum(axis=1).astype(np.float64)
            best = np.maximum(best, inter / np.maximum(nbits + float(_POP[a].sum()) - inter, 1))
        pk = np.zeros(len(keys_u)); np.maximum.at(pk, code, best); pk[np.searchsorted(keys_u, k)] = -1.0
        sel = np.flatnonzero(pk >= 0.45); prox[k] = (list(zip(keys_u[sel].tolist(), pk[sel].tolist())), float(np.max(pk))); new_prox += 1
    fam |= {kk for kk, v in prox[k][0] if v >= 0.5}
pickle.dump({k: prox[k] for k in targets}, open(f"{OUT}/proximity_pc.pkl", "wb"))
blk25 = json.load(open("data/processed/exp31/fp_block.json"))
bkeys = set(blk25["keys"]) | fam
json.dump({"keys": sorted(bkeys), "rows": blk25["rows"]}, open(f"{OUT}/fp_block.json", "w"))
log(f"PubChem-only family keys {len(fam)} (proximity computed for {new_prox}); block keys {len(blk25['keys'])} -> {len(bkeys)}")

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
e11 = json.load(open("experiments/exp31/sets.json"))["E11"]
check = {"pc_query_rows_in_training_rows": len(qset & trset), "pc_answers_with_training_rows": sum(k in by_key for k in targets),
         "E11_query_rows_in_training_rows": len(set(e11["query_rows"]) & trset), "E11_answers_with_training_rows": sum(k in by_key for k in e11["answers"])}
assert all(v == 0 for v in check.values()), check

v3 = json.load(open("hpc/configs/exp25_V3_deep.json"))
v3c = {**v3, "name": "exp35_V3c", "experiment": "exp35", "rows_dir": "exp35_rows"}
json.dump(v3c, open("hpc/configs/exp35_V3c.json", "w"), indent=2)
summary = {"pc_sets": {n: {"molecules": len(v["answers"]), "query_rows": len(v["query_rows"])} for n, v in pc_sets.items()},
           "family_keys": len(fam), "block_keys": len(bkeys), "rows": info, "leak_check": check,
           "exp31_rows": json.load(open("data/processed/exp31/hpc_rows/rows_info.json"))}
json.dump(summary, open(f"{OUT}/s1_summary.json", "w"), indent=2)
log(json.dumps(summary, indent=1))
