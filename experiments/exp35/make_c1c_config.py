"""exp35 S1: write hpc/configs/exp35_C1c.json = exp29_C1's spec, exp35 rows, initialised from the fetched V3c (sha256 from its training.json)."""
import json, hashlib, os
os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
t = json.load(open("data/processed/exp35/V3c/training.json"))
sha = hashlib.sha256(open("data/processed/exp35/V3c/fp_model.npz", "rb").read()).hexdigest()
assert sha == t["fp_model_sha256"]
c = json.load(open("hpc/configs/exp29_C1.json"))
c.update({"name": "exp35_C1c", "experiment": "exp35", "rows_dir": "exp35_rows", "init_spec_npz": "../runs/exp35_V3c/fp_model.npz", "init_spec_sha256": sha})
json.dump(c, open("hpc/configs/exp35_C1c.json", "w"), indent=2)
print("C1c config written, init", sha[:12])
