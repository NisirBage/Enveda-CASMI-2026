# %% [markdown]
# # CASMI 2026: spectral-entropy retrieval (exp02 system)
#
# Offline inference notebook. Inputs to attach:
# - the competition data (train.parquet, test.parquet)
# - the private dataset `casmi26-bundle` (the `casmi` package + `structure_map.parquet`)
#
# There's no internet and no RDKit: the pipeline needs only numpy and pyarrow.

# %%
import csv
import glob
import os
import sys
import time

import pyarrow.parquet as pq


INPUT_ROOT = os.environ.get("CASMI_INPUT_ROOT", "/kaggle/input")      # overridable for local dry runs
WORKING = os.environ.get("CASMI_WORKING_DIR", "/kaggle/working")


def find_one(pattern: str) -> str:
    hits = sorted(glob.glob(os.path.join(INPUT_ROOT, "**", pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {INPUT_ROOT}")
    return hits[0]


TRAIN = find_one("train.parquet")
TEST = find_one("test.parquet")
STRUCTURE_MAP = find_one("structure_map.parquet")
try:
    PKG_ROOT = os.path.dirname(os.path.dirname(find_one(os.path.join("casmi", "pipeline.py"))))
except FileNotFoundError:  # the package was uploaded as casmi.zip and not auto-extracted
    import zipfile

    PKG_ROOT = os.path.join(WORKING, "pkg")
    with zipfile.ZipFile(find_one("casmi.zip")) as zf:
        names = zf.namelist()
        zf.extractall(PKG_ROOT if any(n.startswith("casmi/") for n in names) else os.path.join(PKG_ROOT, "casmi"))
sys.path.insert(0, PKG_ROOT)
print(TRAIN, TEST, STRUCTURE_MAP, PKG_ROOT, sep="\n")

from casmi.pipeline import PipelineConfig, predict, write_submission  # noqa: E402

# %%
t0 = time.time()
test = pq.read_table(TEST)
mol_ids = list(dict.fromkeys(test["molecule_id"].to_pylist()))  # first-seen order, unique
pred = predict(test, TRAIN, STRUCTURE_MAP, PipelineConfig())
write_submission(pred, mol_ids, os.path.join(WORKING, "submission.csv"))
print(f"wrote {len(mol_ids)} rows in {time.time()-t0:.0f}s")

# %%
# Format checks mirroring the official scorer's rejection rules
with open(os.path.join(WORKING, "submission.csv"), newline="", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
ids = [r["molecule_id"] for r in rows]
assert len(ids) == len(set(ids)) == len(mol_ids), "each molecule_id exactly once"
assert set(ids) == set(mol_ids)
for r in rows:
    g = [s for s in r["smiles"].split(";") if s.strip()]
    assert 1 <= len(g) <= 25, r["molecule_id"]
print("submission.csv passes format checks;", sum(len(r["smiles"].split(";")) for r in rows) / len(rows), "guesses/molecule")
