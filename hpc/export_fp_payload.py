"""Local only: build data/processed/hpc_payload_fp/ for fingerprint-model training on the Rachel GPU cluster.

Contents (no RDKit, no pyarrow needed on the cluster):
  data/store_{off,mz,w,pmz,pos,acode,label,fp}.npy   exp22's cleaned-spectrum store (unchanged copies)
  data/train_rows.npy, data/monitor_rows.npy          exactly exp22/exp23's training and monitor spectra (same block, cap, hash split)
  data/exp23_fp_model.npz                             reference weights for the acceptance check
  exp25_rows/{train,monitor}_rows.npy, rows_info.json  exp25's rows (if exported)
  code/casmi/{__init__,fpmodel,rerank_features,fragments}.py, code/hpc/*.py|*.sh|configs
  MANIFEST.json                                       sha256 of every file; reference numbers for acceptance
Usage:  .venv/Scripts/python hpc/export_fp_payload.py   then   tar -czf casmi26_hpc_fp.tgz -C data/processed hpc_payload_fp
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil

import numpy as np
import pyarrow.parquet as pq

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
C22, OUT = "data/processed/exp22", "data/processed/hpc_payload_fp"
SEED = 20261116


def h(s: str) -> int:
    return int.from_bytes(hashlib.sha1(s.encode()).digest()[:8], "big")


def sha(p):
    d = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            d.update(b)
    return d.hexdigest()


def main():
    os.chdir(ROOT)
    if os.path.exists(OUT):
        raise SystemExit(f"{OUT} exists; remove it deliberately to rebuild")
    os.makedirs(f"{OUT}/data")
    os.makedirs(f"{OUT}/code/casmi")
    os.makedirs(f"{OUT}/code/hpc/configs")
    names = ("off", "mz", "w", "pmz", "pos", "acode", "label", "fp")
    for n in names:
        shutil.copy2(f"{C22}/store_{n}.npy", f"{OUT}/data/store_{n}.npy")
    # training / monitor rows exactly as experiments/exp22/train_fp.py (and exp23, which reuses them)
    off = np.load(f"{C22}/store_off.npy")
    label = np.load(f"{C22}/store_label.npy")
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14"])
    assert np.array_equal(sm["row_id"].to_numpy(), np.arange(len(off) - 1))
    keys = sm["scoring_ik14"].to_pylist()
    blk = json.load(open(f"{C22}/fp_block.json"))
    bkeys, brows = set(blk["keys"]), np.array(blk["rows"], np.int64)
    n = off[1:] - off[:-1]
    ok = (label >= 0) & (n > 0)
    ok[brows] = False
    ok &= np.array([k not in bkeys for k in keys])
    by_key = {}
    for r in np.flatnonzero(ok):
        by_key.setdefault(keys[r], []).append(int(r))
    tr, va = [], []
    for k, rs in by_key.items():
        rs = sorted(rs, key=lambda r: h(f"{SEED}:exp22_cap:{r}"))[:32]
        (va if h(f"{SEED}:exp22_val:{k}") % 50 == 0 else tr).extend(rs)
    tr, va = np.array(sorted(tr), np.int64), np.array(sorted(va), np.int64)
    ref = json.load(open("experiments/exp23/fp_training.json"))
    assert len(tr) == ref["train_spectra"] and len(va) == ref["monitor_spectra"], "row selection differs from exp22/exp23"
    np.save(f"{OUT}/data/train_rows.npy", tr)
    np.save(f"{OUT}/data/monitor_rows.npy", va)
    shutil.copy2("data/processed/exp23/fp_model.npz", f"{OUT}/data/exp23_fp_model.npz")
    # exp25 training rows (extended leakage block; experiments/exp25/run.py --stage export), referenced by configs' rows_dir
    if os.path.exists("data/processed/exp25/hpc_rows/rows_info.json"):
        shutil.copytree("data/processed/exp25/hpc_rows", f"{OUT}/exp25_rows")
    for f in ("__init__.py", "fpmodel.py", "rerank_features.py", "fragments.py"):
        shutil.copy2(f"src/casmi/{f}", f"{OUT}/code/casmi/{f}")
    for f in sorted(os.listdir("hpc")):
        if f.endswith((".py", ".sh", ".md")) and f != "export_fp_payload.py":
            shutil.copy2(f"hpc/{f}", f"{OUT}/code/hpc/{f}")
    for f in sorted(os.listdir("hpc/configs")):
        shutil.copy2(f"hpc/configs/{f}", f"{OUT}/code/hpc/configs/{f}")
    sel = ref["selected_epoch"]
    man = {"built_from": {"store": C22, "rows": "experiments/exp22/train_fp.py selection (block, cap 32, monitor hash mod 50)",
                          "reference_model": "data/processed/exp23/fp_model.npz"},
           "reference": {"train_spectra": int(len(tr)), "monitor_spectra": int(len(va)),
                         "exp23_selected_epoch": sel, "exp23_fp_model_sha256": ref["fp_model_sha256"],
                         "exp23_monitor_bce": next(r["monitor_bce"] for r in ref["history"] if r["epoch"] == sel)},
           "files": {}}
    for d, _, fs in os.walk(OUT):
        for f in fs:
            p = os.path.join(d, f)
            man["files"][os.path.relpath(p, OUT).replace(os.sep, "/")] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
    json.dump(man, open(f"{OUT}/MANIFEST.json", "w"), indent=2)
    print(json.dumps(man["reference"], indent=2), f"\n{len(man['files'])} files")


if __name__ == "__main__":
    main()
