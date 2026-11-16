"""Assemble the Kaggle upload folders for an offline code-competition submission.

  data/processed/kaggle_upload/dataset/   -> private Kaggle Dataset `<user>/casmi26-bundle`
      casmi/{__init__,adducts,spectra,pipeline}.py   (numpy + pyarrow only; no RDKit needed)
      structure_map.parquet                          (normalized_smiles -> scoring_ik14, exact_mass)
      dataset-metadata.json
  data/processed/kaggle_upload/notebook/  -> private notebook `<user>/casmi26-exp02-retrieval`
      casmi-submission.ipynb (from kaggle/casmi_submission.py), kernel-metadata.json

Nothing is uploaded by this script.

Usage:  python scripts/build_kaggle_bundle.py --user <kaggle-username>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
MODULES = ["__init__.py", "adducts.py", "spectra.py", "pipeline.py"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--dataset-slug", default="casmi26-bundle")
    ap.add_argument("--kernel-slug", default="casmi26-exp02-retrieval")
    args = ap.parse_args()

    root = os.path.join("data", "processed", "kaggle_upload")
    ds, nb = os.path.join(root, "dataset"), os.path.join(root, "notebook")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(ds, "casmi"))
    os.makedirs(nb)

    for m in MODULES:
        shutil.copy2(os.path.join("src", "casmi", m), os.path.join(ds, "casmi", m))
    shutil.copy2(os.path.join("data", "processed", "submission_bundle", "structure_map.parquet"), ds)
    with open(os.path.join(ds, "dataset-metadata.json"), "w") as fh:
        json.dump({"title": "casmi26-bundle", "id": f"{args.user}/{args.dataset_slug}",
                   "licenses": [{"name": "CC-BY-NC-4.0"}]}, fh, indent=2)

    nb_path = os.path.join(nb, "casmi-submission.ipynb")
    subprocess.run([sys.executable, "-m", "jupytext", "--to", "ipynb", "-o", nb_path,
                    os.path.join("kaggle", "casmi_submission.py")], check=True)
    # Kaggle runs notebooks through papermill, which refuses a notebook without a kernelspec
    nbj = json.load(open(nb_path, encoding="utf-8"))
    nbj.setdefault("metadata", {})["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbj["metadata"]["language_info"] = {"name": "python"}
    with open(nb_path, "w", encoding="utf-8") as fh:
        json.dump(nbj, fh, indent=1)
    with open(os.path.join(nb, "kernel-metadata.json"), "w") as fh:
        json.dump({
            "id": f"{args.user}/{args.kernel_slug}", "title": args.kernel_slug,
            "code_file": "casmi-submission.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": [f"{args.user}/{args.dataset_slug}"],
            "competition_sources": [COMPETITION], "kernel_sources": [], "model_sources": [],
        }, fh, indent=2)

    for d in (ds, nb):
        for dirpath, _, files in os.walk(d):
            for f in sorted(files):
                p = os.path.join(dirpath, f)
                print(f"{os.path.getsize(p):>10,}  {hashlib.sha256(open(p, 'rb').read()).hexdigest()[:12]}  {p}")


if __name__ == "__main__":
    main()
