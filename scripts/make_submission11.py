"""Build a versioned local submission with casmi.pipeline2 + exp29 16-feature reranker + exp33 PubChem documentation prior (sub011, exp34 deployment).

Output: submissions/<name>/{submission.csv, manifest.json}. Never overwrites an existing submission directory.
Settings (lambda, model file) are read from data/processed/submission_bundle_v11/sub011_settings.json
(scripts/build_sub011_bundle.py, from exp05, exp25, exp29 and exp33); pool_popularity.csv from data/external/pubchem_popularity (sha-checked). Inference uses no RDKit (casmi.fprank + casmi.fragrank read the assets);
RDKit is used only for the checks below.

Usage:  python scripts/make_submission11.py --name sub011_exp33_popularity
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict

import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from casmi.evaluation import peak_memory_mb  # noqa: E402
from casmi.identity import canonicalize_smiles_to_ik14  # noqa: E402
from casmi.metric import parse_submission, read_submission_csv  # noqa: E402
from casmi.fragrank import FragmentAsset, query_spectra  # noqa: E402
from casmi.fpmodel import FPModel  # noqa: E402
from casmi.cembed import CEModel  # noqa: E402
from casmi.cerank import load_model_ce, query_embeddings  # noqa: E402
from casmi.poprank import load_pop, rerank_ce_pop, stored_keys  # noqa: E402
from casmi.fprank import candidate_fp_maps, predict_queries, query_fp_spectra  # noqa: E402
from casmi.pipeline2 import Config, score_candidates, write_submission  # noqa: E402

TRAIN, TEST = "data/raw/train.parquet", "data/raw/test.parquet"
ASSETS = "data/processed/submission_bundle_v11"
POPCSV = "data/external/pubchem_popularity/pool_popularity.csv"


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    out = os.path.join("submissions", args.name)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; submissions are never overwritten")
    st = json.load(open(os.path.join(ASSETS, "sub011_settings.json")))
    os.makedirs(out)
    t0 = time.time()
    timings = {}
    test = pq.read_table(TEST)
    mol_ids = list(dict.fromkeys(test["molecule_id"].to_pylist()))
    scored = score_candidates(test, TRAIN, ASSETS, Config())
    timings["score_candidates"] = round(time.time() - t0, 1)
    t1 = time.time()
    fps = query_fp_spectra(test, Config())
    preds = predict_queries(FPModel.load(os.path.join(ASSETS, st["fp_model"])), fps)
    cem = CEModel.load(os.path.join(ASSETS, st["ce_model"]))
    qemb = query_embeddings(cem, fps)
    timings["fp_predict"] = round(time.time() - t1, 1)
    t1 = time.time()
    tfp, cfp = candidate_fp_maps(ASSETS)
    asset = FragmentAsset(ASSETS)
    timings["load_fragments"] = round(time.time() - t1, 1)
    t1 = time.time()
    pop = load_pop(POPCSV, st["pop_sha256"])
    ranked = rerank_ce_pop(scored, query_spectra(test, Config()), preds, qemb, asset, st["lambda"], load_model_ce(os.path.join(ASSETS, st["model"])),
                           cem, tfp, cfp, pop, stored_keys(ASSETS), st["pop_weight"])
    del asset, tfp, cfp
    timings["fragment_rerank"] = round(time.time() - t1, 1)
    t1 = time.time()
    path = os.path.join(out, "submission.csv")
    write_submission(ranked, mol_ids, path)
    timings["merge_and_write"] = round(time.time() - t1, 1)
    runtime = time.time() - t0

    guesses = parse_submission(read_submission_csv(path))
    assert list(guesses) == mol_ids
    n_bad, n_dupe, n_guess = 0, 0, 0
    for g in guesses.values():
        keys = [canonicalize_smiles_to_ik14(s) for s in g]
        n_guess += len(keys)
        n_bad += sum(k is None for k in keys)
        n_dupe += len(keys) - len(set(keys))
    assert n_bad == 0, f"{n_bad} guesses fail to parse"

    exp = json.load(open("experiments/exp33/results.json"))
    eqv = json.load(open("experiments/exp34/equivalence.json"))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "kaggle"],
                                capture_output=True, text=True).stdout.strip())
    kinds = {k: sum(1 for v in ranked.values() for kind, _, _ in v if kind == k) for k in ("train", "coconut", "external")}
    manifest = {
        "name": args.name, "system": "exp33 (rule met): sub010 (exp29 16-feature pairwise logistic ranking) followed by z(score) + 0.15 x PubChem documentation prior",
        "git_commit": commit, "git_code_dirty": dirty, "settings": st, "config": asdict(Config()), "n_molecules": len(mol_ids),
        "n_guesses": n_guess, "guesses_by_source": kinds,
        "rows_without_candidates_fallback_C": sum(1 for m in mol_ids if not ranked.get(m)),
        "rows_with_fewer_than_25": sum(1 for g in guesses.values() if len(g) < 25), "duplicate_scoring_keys_within_rows": n_dupe,
        "runtime_seconds_local": round(runtime, 1), "timings": timings, "peak_memory_mb": round(peak_memory_mb(), 1),
        "inputs": {"test_sha256": sha(TEST), "assets": json.load(open(f"{ASSETS}/assets_manifest.json"))["outputs"]},
        "submission_sha256": sha(path),
        "validation": {"exp33_decision": exp["decision"], "E10_P050": exp["results"]["pop"]["E10_P050"],
                       "E11_P050": exp["results"]["pop"]["E11_P050"], "guards": {n: exp["results"]["pop"][n] for n in ("E9", "np_class1", "e180_class1")},
                       "equivalence_exp34": {"ranks_identical": eqv["ranks_identical"]}},
        "pre_registration": "experiments/exp33/config.json",
        "note": "local test.parquet consists of training examples; this file checks format/runtime only",
        "leaderboard": None,
    }
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("config", "inputs", "validation")}, indent=2, default=str))


if __name__ == "__main__":
    main()
