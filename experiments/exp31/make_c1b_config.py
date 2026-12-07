"""exp31 S1: write hpc/configs/exp31_C1b.json = exp29_C1's spec, exp31 rows, initialised from the fetched V3b (sha256 from its training.json)."""
import json, hashlib, os
os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
t = json.load(open("data/processed/exp31/V3b/training.json"))
sha = hashlib.sha256(open("data/processed/exp31/V3b/fp_model.npz", "rb").read()).hexdigest()
assert sha == t["fp_model_sha256"]
c = json.load(open("hpc/configs/exp29_C1.json"))
c.update({"name": "exp31_C1b", "experiment": "exp31", "rows_dir": "exp31_rows", "init_spec_npz": "../runs/exp31_V3b/fp_model.npz", "init_spec_sha256": sha})
json.dump(c, open("hpc/configs/exp31_C1b.json", "w"), indent=2)
print("C1b config written, init", sha[:12])
