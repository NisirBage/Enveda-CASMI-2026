"""Build a versioned local submission with casmi.pipeline and validate it.

Output: submissions/<name>/{submission.csv, manifest.json}. Refuses to overwrite an existing submission directory.
Checks: the official scorer's format rules (casmi.metric.parse_submission), one row per test molecule_id, every guess
parses in RDKit 2026.03.3, and no duplicate scoring keys within a row.

NOTE: the local test.parquet is a placeholder built from training examples. This run checks format and runtime;
its predictions aren't a performance estimate (the answers' own spectra are in the reference).

Usage:  python scripts/make_submission.py --name sub001_exp02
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
from casmi.pipeline import PipelineConfig, predict, write_submission  # noqa: E402

TRAIN, TEST = "data/raw/train.parquet", "data/raw/test.parquet"
SMAP = "data/processed/submission_bundle/structure_map.parquet"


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
    os.makedirs(out)
    t0 = time.time()
    test = pq.read_table(TEST)
    mol_ids = list(dict.fromkeys(test["molecule_id"].to_pylist()))
    cfg = PipelineConfig()
    pred = predict(test, TRAIN, SMAP, cfg)
    path = os.path.join(out, "submission.csv")
    write_submission(pred, mol_ids, path)
    runtime = time.time() - t0

    guesses = parse_submission(read_submission_csv(path))
    assert list(guesses) == mol_ids, "row order / ids differ from test molecule_ids"
    n_bad, n_dupe = 0, 0
    for g in guesses.values():
        keys = [canonicalize_smiles_to_ik14(s) for s in g]
        n_bad += sum(k is None for k in keys)
        n_dupe += len(keys) - len(set(keys))
    assert n_bad == 0, f"{n_bad} guesses fail to parse"
    assert n_dupe == 0, f"{n_dupe} duplicate scoring keys"

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = {
        "name": args.name, "system": "exp02 ent_meanmax (casmi.pipeline)", "git_commit": commit,
        "config": asdict(cfg), "n_molecules": len(mol_ids),
        "guesses_per_molecule": sum(map(len, guesses.values())) / len(guesses),
        "runtime_seconds_local": round(runtime, 1), "peak_memory_mb": round(peak_memory_mb(), 1),
        "inputs": {"test_sha256": sha(TEST), "structure_map_sha256": sha(SMAP)},
        "submission_sha256": sha(path),
        "validation": json.load(open("data/processed/submission_bundle/pipeline_validation.json")),
        "checks": "official format rules OK; all guesses parse (RDKit 2026.03.3); no duplicate scoring keys per row",
        "note": "local test.parquet consists of training examples; this file checks format/runtime only",
        "leaderboard": None,
    }
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
