"""Build a versioned local submission with casmi.pipeline2 (exp05 system) and validate it.

Output: submissions/<name>/{submission.csv, manifest.json}. Never overwrites an existing submission directory.
Checks: official format rules, one row per test molecule_id, every guess parses in RDKit 2026.03.3, and no duplicate
scoring keys within a row (reported; COCONUT guesses are deduplicated by fast key only).

Usage:  python scripts/make_submission2.py --name sub002_exp05
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
from casmi.pipeline2 import Config, merge, score_candidates, write_submission  # noqa: E402

TRAIN, TEST = "data/raw/train.parquet", "data/raw/test.parquet"
ASSETS = "data/processed/submission_bundle_v2"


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
    exp = json.load(open("experiments/exp05/results.json"))
    lam = exp["selected_lambda"]
    os.makedirs(out)
    t0 = time.time()
    test = pq.read_table(TEST)
    mol_ids = list(dict.fromkeys(test["molecule_id"].to_pylist()))
    scored = score_candidates(test, TRAIN, ASSETS, Config())
    ranked = merge(scored, lam)
    path = os.path.join(out, "submission.csv")
    write_submission(ranked, mol_ids, path)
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

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = {
        "name": args.name, "system": "exp05 (casmi.pipeline2): class-1 entropy matching + COCONUT analog transfer",
        "git_commit": commit, "lambda": lam, "config": asdict(Config()), "n_molecules": len(mol_ids),
        "n_guesses": n_guess, "n_coconut_guesses": sum(1 for v in ranked.values() for k, _, _ in v if k == "coconut"),
        "duplicate_scoring_keys_within_rows": n_dupe,
        "runtime_seconds_local": round(runtime, 1), "peak_memory_mb": round(peak_memory_mb(), 1),
        "inputs": {"test_sha256": sha(TEST), "assets": json.load(open(f"{ASSETS}/assets_manifest.json"))["outputs"]},
        "submission_sha256": sha(path),
        "validation": {"official": exp.get("official"), "objective": exp["grid"][str(lam)]["objective"]},
        "note": "local test.parquet consists of training examples; this file checks format/runtime only",
        "leaderboard": None,
    }
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    with open(os.path.join(ASSETS, "sub002_settings.json"), "w") as fh:
        json.dump({"lambda": lam, "source": "experiments/exp05/results.json selected_lambda"}, fh)
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("config", "inputs")}, indent=2))


if __name__ == "__main__":
    main()
