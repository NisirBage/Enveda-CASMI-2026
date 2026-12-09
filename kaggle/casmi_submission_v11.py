# %% [markdown]
# # CASMI 2026: class-1 spectral matching + COCONUT analog transfer, re-ranked by fragment + fingerprint-model + contrastive features with a PubChem documentation prior (exp33 system, sub011)
#
# Offline inference notebook. Inputs to attach:
# - the competition data (train.parquet, test.parquet)
# - the private dataset `casmi26-bundle-v11`: the `casmi` package, `structure_map.parquet`, `coconut.parquet`, the fragment asset
#   `frag_*.parquet` (precomputed offline with RDKit), `fp_model.npz` (exp25 V3_deep spectrum -> fingerprint MLP weights), `ce_model.npz` (exp29 contrastive spectrum/molecule embedding) and
#   `rerank_model_ce.json` (exp29 16-feature pairwise logistic coefficients)
# - the public dataset `dmitriigluzdov/casmi26-pubchem-popularity-prior` (only `pool_popularity.csv` is read; its sha256 is checked)
#
# Candidate order: z(sub010 score) + 0.15 x pop, pop = ln(1 + PubChem substances) + ln(1 + PubMed articles) (exp33).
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
ASSETS = os.path.dirname(find_one("frag_masses.parquet"))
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

import math  # noqa: E402

from casmi.fragrank import FragmentAsset, query_spectra  # noqa: E402
from casmi.fpmodel import FPModel  # noqa: E402
from casmi.cembed import CEModel  # noqa: E402
from casmi.cerank import load_model_ce, query_embeddings  # noqa: E402
from casmi.poprank import load_pop, rerank_ce_pop, stored_keys  # noqa: E402
from casmi.fprank import candidate_fp_maps, predict_queries, query_fp_spectra  # noqa: E402
from casmi.pipeline2 import Config, score_candidates, write_submission  # noqa: E402

SETTINGS = json.load(open(os.path.join(ASSETS, "sub011_settings.json")))
LAMBDA = SETTINGS["lambda"]
print(SETTINGS)

# %%
t0 = time.time()
test = pq.read_table(TEST)
mol_ids = list(dict.fromkeys(test["molecule_id"].to_pylist()))
scored = score_candidates(test, TRAIN, ASSETS, Config())
print(f"scored training + COCONUT in {time.time()-t0:.0f}s")
fps = query_fp_spectra(test, Config())
preds = predict_queries(FPModel.load(os.path.join(ASSETS, SETTINGS["fp_model"])), fps)
cem = CEModel.load(os.path.join(ASSETS, SETTINGS["ce_model"]))
qemb = query_embeddings(cem, fps)
print(f"fingerprint predictions for {sum(v is not None for v in preds.values())} molecules in {time.time()-t0:.0f}s")
tfp, cfp = candidate_fp_maps(ASSETS)
asset = FragmentAsset(ASSETS)
POP = load_pop(find_one(SETTINGS["pop_file"]), SETTINGS["pop_sha256"])
print(f"popularity prior: {len(POP):,} keys (sha256 checked) in {time.time()-t0:.0f}s")
ranked = rerank_ce_pop(scored, query_spectra(test, Config()), preds, qemb, asset, LAMBDA,
                       load_model_ce(os.path.join(ASSETS, SETTINGS["model"])), cem, tfp, cfp, POP, stored_keys(ASSETS),
                       SETTINGS["pop_weight"])
del asset, tfp, cfp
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
