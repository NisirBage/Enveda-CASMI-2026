# %% [markdown]
# # CASMI 2026: training + COCONUT + PubChem (NP >= 1) candidates, 17-feature reranker and a PubChem documentation prior (exp35 system, sub012)
#
# Offline inference notebook. Inputs to attach:
# - the competition data (train.parquet, test.parquet)
# - the private dataset `casmi26-bundle-v12`: the `casmi` package, `structure_map.parquet`, `coconut.parquet`, the fragment asset
#   `frag_*.parquet`, `fp_model.npz` (exp35 V3c), `ce_model.npz` (exp35 C1c), `rerank_model_pcpop.json` (exp35 17-feature model),
#   `pc_pop.npy` (PubChem documentation prior aligned to the PubChem table) and `sub012_settings.json`
# - the private dataset `casmi26-bundle-v7`: `pubchem_np1.parquet` (PubChem NP >= 1 structures) and `pcfrag_*.parquet` (their fragments)
# - the public dataset `dmitriigluzdov/casmi26-pubchem-popularity-prior` (only `pool_popularity.csv` is read)
#
# Every file read from another dataset is checked against the sha256 recorded in sub012_settings.json.
# Candidate order: z(exp35 score) + 0.15 x pop, pop = ln(1 + PubChem substances) + ln(1 + PubMed articles).
#
# There's no internet and no RDKit: numpy and pyarrow only.

# %%
import csv
import glob
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq

INPUT_ROOT = os.environ.get("CASMI_INPUT_ROOT", "/kaggle/input")  # overridable for local dry runs
WORKING = os.environ.get("CASMI_WORKING_DIR", "/kaggle/working")


def find_one(pattern: str, root: str = None) -> str:
    hits = sorted(glob.glob(os.path.join(root or INPUT_ROOT, "**", pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {root or INPUT_ROOT}")
    return hits[0]


TRAIN = find_one("train.parquet")
TEST = find_one("test.parquet")
ASSETS = os.path.dirname(find_one("sub012_settings.json"))
PUBCHEM_DIR = os.path.dirname(find_one("pubchem_np1.parquet"))
try:
    PKG_ROOT = os.path.dirname(os.path.dirname(find_one(os.path.join("casmi", "pcpoprank.py"))))
except FileNotFoundError:  # the package was uploaded as casmi.zip and not auto-extracted
    import zipfile

    PKG_ROOT = os.path.join(WORKING, "pkg")
    with zipfile.ZipFile(os.path.join(ASSETS, "casmi.zip")) as zf:
        names = zf.namelist()
        zf.extractall(PKG_ROOT if any(n.startswith("casmi/") for n in names) else os.path.join(PKG_ROOT, "casmi"))
sys.path.insert(0, PKG_ROOT)
print(TRAIN, TEST, ASSETS, PUBCHEM_DIR, PKG_ROOT, sep="\n")

from casmi.cembed import CEModel  # noqa: E402
from casmi.cerank import query_embeddings  # noqa: E402
from casmi.fpmodel import FPModel  # noqa: E402
from casmi.fprank import candidate_fp_maps, predict_queries, query_fp_spectra  # noqa: E402
from casmi.fragrank import FragmentAsset, query_spectra  # noqa: E402
from casmi.pcpoprank import load_model_pcpop, pubchem_maps, rerank_pc_pop  # noqa: E402
from casmi.pcrank import pubchem_smiles  # noqa: E402
from casmi.pipeline2 import Config, load_external, score_candidates, score_external, write_submission  # noqa: E402
from casmi.poprank import file_sha256, load_pop, stored_keys  # noqa: E402

SETTINGS = json.load(open(os.path.join(ASSETS, "sub012_settings.json")))
LAMBDA = SETTINGS["lambda"]
print(SETTINGS)
for f, want in [(SETTINGS["pubchem"], SETTINGS["pubchem_sha256"])] + list(SETTINGS["pcfrag_sha256"].items()):
    if file_sha256(os.path.join(PUBCHEM_DIR, f)) != want:
        raise ValueError(f"{f} differs from the evaluated file")
print("PubChem table and fragments: sha256 checked")

# %%
t0 = time.time()
test = pq.read_table(TEST)
mol_ids = list(dict.fromkeys(test["molecule_id"].to_pylist()))
scored = score_candidates(test, TRAIN, ASSETS, Config())
print(f"scored training + COCONUT in {time.time()-t0:.0f}s")
ext = load_external(os.path.join(PUBCHEM_DIR, SETTINGS["pubchem"]))
external = score_external(scored, **ext)
need = pubchem_smiles(external)
pfp, pc_pop = pubchem_maps(ext, np.load(os.path.join(ASSETS, SETTINGS["pc_pop"])), need)
del ext
print(f"PubChem candidates ({len(need):,} structures) in {time.time()-t0:.0f}s")
fps = query_fp_spectra(test, Config())
preds = predict_queries(FPModel.load(os.path.join(ASSETS, SETTINGS["fp_model"])), fps)
cem = CEModel.load(os.path.join(ASSETS, SETTINGS["ce_model"]))
qemb = query_embeddings(cem, fps)
print(f"fingerprint predictions for {sum(v is not None for v in preds.values())} molecules in {time.time()-t0:.0f}s")
tfp, cfp = candidate_fp_maps(ASSETS)
asset = FragmentAsset(ASSETS)
pc_asset = FragmentAsset(PUBCHEM_DIR, prefix=SETTINGS["pubchem_fragments_prefix"], only=need)
POP = load_pop(find_one(SETTINGS["pop_file"]), SETTINGS["pop_sha256"])
print(f"popularity prior: {len(POP):,} pool keys (sha256 checked) in {time.time()-t0:.0f}s")
ranked = rerank_pc_pop(scored, external, query_spectra(test, Config()), preds, qemb, asset, pc_asset, LAMBDA,
                       load_model_pcpop(os.path.join(ASSETS, SETTINGS["model"])), cem, tfp, cfp, pfp, POP, stored_keys(ASSETS),
                       pc_pop, SETTINGS["pop_weight"])
del asset, pc_asset, tfp, cfp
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
n_by = {k: sum(1 for v in ranked.values() for kind, _, _ in v if kind == k) for k in ("train", "coconut", "pubchem")}
print("submission.csv passes format checks; guesses by source:", n_by)
