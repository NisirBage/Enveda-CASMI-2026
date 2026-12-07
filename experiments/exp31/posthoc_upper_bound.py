"""exp31 post-hoc diagnostic (after the S3 gate failed; decides nothing): is each E11 answer one listed edit away from ANY structure
left in the pool, ignoring retrieval? Applies casmi.generate.edit_products to the answer (the rule set holds most edits in both
directions) and looks the products' fast keys up among the remaining pool structures of each stratum."""
import importlib.util, json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("s23", os.path.join(HERE, "s23.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import pyarrow.parquet as pq
from casmi.generate import edit_products
P = m.pool(); R = pickle.load(open(f"{m.OUT}/e11_strata.pkl", "rb"))
answers = json.load(open(os.path.join(HERE, "sets.json")))["E11"]["answers"]
sm = pq.read_table(f"{m.ASSETS}/structure_map.parquet", columns=["scoring_ik14", "normalized_smiles"]).to_pydict()
smi_of = {}
for k, s in zip(sm["scoring_ik14"], sm["normalized_smiles"]): smi_of.setdefault(k, s)
idx = {}
for i, f in enumerate(P["fast"]): idx.setdefault(f, []).append(i)
out = {s: 0 for s in ("Q100", "Q070", "Q050")}
for k in answers:
    hits = {i for _, _, _, pk in edit_products(smi_of[k]) for i in idx.get(pk, [])}
    for s in out:
        out[s] += bool(hits - set(R[k][s].tolist()))
res = {"note": "post hoc, after the gate failed; upper bound for any seed retrieval with this rule set", "n": len(answers),
       **{f"E11_{s}_one_edit_from_pool": {"count": v, "share": v / len(answers)} for s, v in out.items()}}
json.dump(res, open(os.path.join(HERE, "posthoc_upper_bound.json"), "w"), indent=2); print(json.dumps(res, indent=1))
