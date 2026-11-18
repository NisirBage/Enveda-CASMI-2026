# %% [markdown]
# # CASMI 2026: class-1 spectral matching + COCONUT and PubChem analog transfer (exp10 system, sub003)
#
# Offline inference notebook. Inputs to attach:
# - the competition data (train.parquet, test.parquet)
# - the private dataset `casmi26-bundle-v3`: the `casmi` package, `structure_map.parquet`, `coconut.parquet` and `pubchem.parquet`
#   (COCONUT 2026-11, CC0; PubChem (NCBI) NP-like subset; precomputed Morgan fingerprints)
#
# There's no internet and no RDKit: numpy and pyarrow only.

# %%
import csv
import glob
import json
import os
import sys
import time

import pyarrow.parquet as pq

INPUT_ROOT = os.environ.get("CASMI_INPUT_ROOT", "/kaggle/input")  # overridable for local dry runs
WORKING = os.environ.get("CASMI_WORKING_DIR", "/kaggle/working")


def find_one(pattern: str) -> str:
    hits = sorted(glob.glob(os.path.join(INPUT_ROOT, "**", pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {INPUT_ROOT}")
    return hits[0]


TRAIN = find_one("train.parquet")
TEST = find_one("test.parquet")
ASSETS = os.path.dirname(find_one("coconut.parquet"))
try:
    PKG_ROOT = os.path.dirname(os.path.dirname(find_one(os.path.join("casmi", "pipeline2.py"))))
except FileNotFoundError:  # the package was uploaded as casmi.zip and not auto-extracted
    import zipfile

    PKG_ROOT = os.path.join(WORKING, "pkg")
    with zipfile.ZipFile(find_one("casmi.zip")) as zf:
        names = zf.namelist()
        zf.extractall(PKG_ROOT if any(n.startswith("casmi/") for n in names) else os.path.join(PKG_ROOT, "casmi"))
sys.path.insert(0, PKG_ROOT)
print(TRAIN, TEST, ASSETS, PKG_ROOT, sep="\n")

from casmi.pipeline2 import Config, load_external, merge, score_candidates, score_external, write_submission  # noqa: E402

SETTINGS = json.load(open(os.path.join(ASSETS, "sub003_settings.json")))
LAMBDA = SETTINGS["lambda"]
print(SETTINGS)

# %%
t0 = time.time()
test = pq.read_table(TEST)
mol_ids = list(dict.fromkeys(test["molecule_id"].to_pylist()))
scored = score_candidates(test, TRAIN, ASSETS, Config())
print(f"scored training + COCONUT in {time.time()-t0:.0f}s")
ext = load_external(os.path.join(ASSETS, "pubchem.parquet"))
external = score_external(scored, **ext)
del ext
ranked = merge(scored, LAMBDA, external=external, ext_mu=SETTINGS["pubchem_mu"], ext_tau=SETTINGS["pubchem_tau"])
write_submission(ranked, mol_ids, os.path.join(WORKING, "submission.csv"))
print(f"wrote {len(mol_ids)} rows in {time.time()-t0:.0f}s")

# %%
with open(os.path.join(WORKING, "submission.csv"), newline="", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
ids = [r["molecule_id"] for r in rows]
assert len(ids) == len(set(ids)) == len(mol_ids), "each molecule_id exactly once"
assert set(ids) == set(mol_ids)
for r in rows:
    g = [s for s in r["smiles"].split(";") if s.strip()]
    assert 1 <= len(g) <= 25, r["molecule_id"]
n_by = {k: sum(1 for v in ranked.values() for kind, _, _ in v if kind == k) for k in ("train", "coconut", "external")}
print("submission.csv passes format checks; guesses by source:", n_by)
