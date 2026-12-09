"""Assemble the Kaggle upload folders for an offline code-competition submission.

  data/processed/kaggle_upload/dataset/   -> private Kaggle Dataset `<user>/casmi26-bundle`
      casmi/{__init__,adducts,spectra,pipeline}.py   (numpy + pyarrow only; no RDKit needed)
      structure_map.parquet                          (normalized_smiles -> scoring_ik14, exact_mass)
      dataset-metadata.json
  data/processed/kaggle_upload/notebook/  -> private notebook `<user>/casmi26-exp02-retrieval`
      casmi-submission.ipynb (from kaggle/casmi_submission.py), kernel-metadata.json

Nothing is uploaded by this script.

--system v3 (sub003, exp10) builds data/processed/kaggle_upload_v3/: as v2 plus pubchem.parquet and sub003_settings.json,
notebook `<user>/casmi26-exp10-pubchem` (from kaggle/casmi_submission_v3.py).

--system v2 (sub002, exp05) builds data/processed/kaggle_upload_v2/ instead: dataset `<user>/casmi26-bundle-v2`
(casmi/{__init__,adducts,spectra,fragindex,pipeline2}.py, structure_map.parquet and coconut.parquet with fingerprints,
sub002_settings.json) and notebook `<user>/casmi26-exp05-coconut` (from kaggle/casmi_submission_v2.py).

Usage:  python scripts/build_kaggle_bundle.py --user <kaggle-username> [--system v1|v2|v3|v4|v5|v6|v7|v8|v9|v10|v11|v12]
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
SYSTEMS = {
    "v1": {"modules": ["__init__.py", "adducts.py", "spectra.py", "pipeline.py"],
           "assets": ["data/processed/submission_bundle/structure_map.parquet"],
           "notebook": "kaggle/casmi_submission.py", "root": "data/processed/kaggle_upload",
           "dataset": "casmi26-bundle", "kernel": "casmi26-exp02-retrieval"},
    "v2": {"modules": ["__init__.py", "adducts.py", "spectra.py", "fragindex.py", "pipeline2.py"],
           "assets": ["data/processed/submission_bundle_v2/structure_map.parquet",
                      "data/processed/submission_bundle_v2/coconut.parquet",
                      "data/processed/submission_bundle_v2/sub002_settings.json"],
           "notebook": "kaggle/casmi_submission_v2.py", "root": "data/processed/kaggle_upload_v2",
           "dataset": "casmi26-bundle-v2", "kernel": "casmi26-exp05-coconut"},
    "v3": {"modules": ["__init__.py", "adducts.py", "spectra.py", "fragindex.py", "pipeline2.py"],
           "assets": ["data/processed/submission_bundle_v3/structure_map.parquet",
                      "data/processed/submission_bundle_v3/coconut.parquet",
                      "data/processed/submission_bundle_v3/pubchem.parquet",
                      "data/processed/submission_bundle_v3/sub003_settings.json"],
           "notebook": "kaggle/casmi_submission_v3.py", "root": "data/processed/kaggle_upload_v3",
           "dataset": "casmi26-bundle-v3", "kernel": "casmi26-exp10-pubchem"},
    "v4": {"modules": ["__init__.py", "adducts.py", "spectra.py", "fragindex.py", "pipeline2.py", "generated.py"],
           "assets": ["data/processed/submission_bundle_v4/" + f for f in
                      ("structure_map.parquet", "coconut.parquet", "gen_parents.parquet", "gen_provenance.parquet",
                       "gen_products.parquet", "gen_rules.json", "gen_manifest.json", "sub004_settings.json")],
           "notebook": "kaggle/casmi_submission_v4.py", "root": "data/processed/kaggle_upload_v4",
           "dataset": "casmi26-bundle-v4", "kernel": "casmi26-exp12-generated"},
    "v5": {"modules": ["__init__.py", "adducts.py", "spectra.py", "fragindex.py", "pipeline2.py", "fragments.py", "fragrank.py"],
           "assets": ["data/processed/submission_bundle_v5/" + f for f in
                      ("structure_map.parquet", "coconut.parquet", "frag_index.parquet", "frag_masses.parquet", "frag_manifest.json",
                       "sub005_settings.json")],
           "notebook": "kaggle/casmi_submission_v5.py", "root": "data/processed/kaggle_upload_v5",
           "dataset": "casmi26-bundle-v5", "kernel": "casmi26-exp16b-fragments"},
    "v6": {"modules": ["__init__.py", "adducts.py", "spectra.py", "fragindex.py", "pipeline2.py", "fragments.py", "fragrank.py",
                       "rerank_features.py", "learnrank.py"],
           "assets": ["data/processed/submission_bundle_v6/" + f for f in
                      ("structure_map.parquet", "coconut.parquet", "frag_index.parquet", "frag_masses.parquet", "frag_manifest.json",
                       "rerank_model.json", "sub006_settings.json")],
           "notebook": "kaggle/casmi_submission_v6.py", "root": "data/processed/kaggle_upload_v6",
           "dataset": "casmi26-bundle-v6", "kernel": "casmi26-exp18-learnrank"},
    "v7": {"modules": ["__init__.py", "adducts.py", "spectra.py", "fragindex.py", "pipeline2.py", "fragments.py", "fragrank.py",
                       "rerank_features.py", "learnrank.py", "pcrank.py"],
           "assets": ["data/processed/submission_bundle_v7/" + f for f in
                      ("structure_map.parquet", "coconut.parquet", "frag_index.parquet", "frag_masses.parquet", "frag_manifest.json",
                       "pubchem_np1.parquet", "pcfrag_index.parquet", "pcfrag_masses.parquet", "pcfrag_manifest.json",
                       "rerank_model_pc.json", "sub007_settings.json")],
           "notebook": "kaggle/casmi_submission_v7.py", "root": "data/processed/kaggle_upload_v7",
           "dataset": "casmi26-bundle-v7", "kernel": "casmi26-exp20-pubchem-probe"},
    "v8": {"modules": ["__init__.py", "adducts.py", "spectra.py", "fragindex.py", "pipeline2.py", "fragments.py", "fragrank.py",
                       "rerank_features.py", "learnrank.py", "fpmodel.py", "fprank.py"],
           "assets": ["data/processed/submission_bundle_v8/" + f for f in
                      ("structure_map.parquet", "coconut.parquet", "frag_index.parquet", "frag_masses.parquet", "frag_manifest.json",
                       "fp_model.npz", "rerank_model_fp.json", "sub008_settings.json")],
           "notebook": "kaggle/casmi_submission_v8.py", "root": "data/processed/kaggle_upload_v8",
           "dataset": "casmi26-bundle-v8", "kernel": "casmi26-exp23-fingerprint-probe"},
    "v9": {"modules": ["__init__.py", "adducts.py", "spectra.py", "fragindex.py", "pipeline2.py", "fragments.py", "fragrank.py",
                       "rerank_features.py", "learnrank.py", "fpmodel.py", "fprank.py"],
           "assets": ["data/processed/submission_bundle_v9/" + f for f in
                      ("structure_map.parquet", "coconut.parquet", "frag_index.parquet", "frag_masses.parquet", "frag_manifest.json",
                       "fp_model.npz", "rerank_model_fp.json", "sub009_settings.json")],
           "notebook": "kaggle/casmi_submission_v9.py", "root": "data/processed/kaggle_upload_v9",
           "dataset": "casmi26-bundle-v9", "kernel": "casmi26-exp26-v3-fingerprint"},
    "v10": {"modules": ["__init__.py", "adducts.py", "spectra.py", "fragindex.py", "pipeline2.py", "fragments.py", "fragrank.py",
                        "rerank_features.py", "learnrank.py", "fpmodel.py", "fprank.py", "cembed.py", "cerank.py"],
            "assets": ["data/processed/submission_bundle_v10/" + f for f in
                       ("structure_map.parquet", "coconut.parquet", "frag_index.parquet", "frag_masses.parquet", "frag_manifest.json",
                        "fp_model.npz", "ce_model.npz", "rerank_model_ce.json", "sub010_settings.json")],
            "notebook": "kaggle/casmi_submission_v10.py", "root": "data/processed/kaggle_upload_v10",
            "dataset": "casmi26-bundle-v10", "kernel": "casmi26-exp29-contrastive"},
    "v11": {"modules": ["__init__.py", "adducts.py", "spectra.py", "fragindex.py", "pipeline2.py", "fragments.py", "fragrank.py",
                        "rerank_features.py", "learnrank.py", "fpmodel.py", "fprank.py", "cembed.py", "cerank.py", "poprank.py"],
            "assets": ["data/processed/submission_bundle_v11/" + f for f in
                       ("structure_map.parquet", "coconut.parquet", "frag_index.parquet", "frag_masses.parquet", "frag_manifest.json",
                        "fp_model.npz", "ce_model.npz", "rerank_model_ce.json", "sub011_settings.json")],
            "notebook": "kaggle/casmi_submission_v11.py", "root": "data/processed/kaggle_upload_v11",
            "dataset": "casmi26-bundle-v11", "kernel": "casmi26-exp33-popularity",
            "public_sources": ["dmitriigluzdov/casmi26-pubchem-popularity-prior"]},
    "v12": {"modules": ["__init__.py", "adducts.py", "spectra.py", "fragindex.py", "pipeline2.py", "fragments.py", "fragrank.py",
                        "rerank_features.py", "learnrank.py", "fpmodel.py", "fprank.py", "cembed.py", "cerank.py", "poprank.py",
                        "pcrank.py", "pcpoprank.py"],
            "assets": ["data/processed/submission_bundle_v12/" + f for f in
                       ("structure_map.parquet", "coconut.parquet", "frag_index.parquet", "frag_masses.parquet", "frag_manifest.json",
                        "fp_model.npz", "ce_model.npz", "rerank_model_pcpop.json", "pc_pop.npy", "sub012_settings.json")],
            "notebook": "kaggle/casmi_submission_v12.py", "root": "data/processed/kaggle_upload_v12",
            "dataset": "casmi26-bundle-v12", "kernel": "casmi26-exp35-pubchem-prior",
            "public_sources": ["nisirsanangbage/casmi26-bundle-v7", "dmitriigluzdov/casmi26-pubchem-popularity-prior"]},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--system", choices=sorted(SYSTEMS), default="v1")
    ap.add_argument("--dataset-slug", default=None)
    ap.add_argument("--kernel-slug", default=None)
    args = ap.parse_args()
    sysd = SYSTEMS[args.system]
    args.dataset_slug = args.dataset_slug or sysd["dataset"]
    args.kernel_slug = args.kernel_slug or sysd["kernel"]

    root = sysd["root"]
    ds, nb = os.path.join(root, "dataset"), os.path.join(root, "notebook")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(ds, "casmi"))
    os.makedirs(nb)

    for m in sysd["modules"]:
        shutil.copy2(os.path.join("src", "casmi", m), os.path.join(ds, "casmi", m))
    for a in sysd["assets"]:
        shutil.copy2(a, ds)
    with open(os.path.join(ds, "dataset-metadata.json"), "w") as fh:
        json.dump({"title": args.dataset_slug, "id": f"{args.user}/{args.dataset_slug}",
                   "licenses": [{"name": "CC-BY-NC-4.0"}]}, fh, indent=2)

    nb_path = os.path.join(nb, "casmi-submission.ipynb")
    subprocess.run([sys.executable, "-m", "jupytext", "--to", "ipynb", "-o", nb_path,
                    sysd["notebook"]], check=True)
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
            "dataset_sources": [f"{args.user}/{args.dataset_slug}"] + sysd.get("public_sources", []),
            "competition_sources": [COMPETITION], "kernel_sources": [], "model_sources": [],
        }, fh, indent=2)

    for d in (ds, nb):
        for dirpath, _, files in os.walk(d):
            for f in sorted(files):
                p = os.path.join(dirpath, f)
                print(f"{os.path.getsize(p):>10,}  {hashlib.sha256(open(p, 'rb').read()).hexdigest()[:12]}  {p}")


if __name__ == "__main__":
    main()
