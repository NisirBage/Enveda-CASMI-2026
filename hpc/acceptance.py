"""Acceptance checks on the cluster before any fingerprint training run. Exit 0 only if all pass.

1. Payload integrity: sha256 of every file equals MANIFEST.json.
2. Rows: train/monitor counts equal the reference (exp22/exp23 selection).
3. numpy reference: exp23's weights (casmi.fpmodel.FPModel, CPU) reproduce exp23's recorded monitor BCE on the monitor set.
4. GPU equivalence: the same weights in the PyTorch model give the same monitor BCE (|diff| < 1e-5) and probabilities
   (max |diff| < 1e-4) on the GPU; numpy -> torch -> numpy weight round trip is exact.
Usage:  python hpc/acceptance.py --payload <payload dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from casmi.fpmodel import DIM, NBITS, FPModel  # noqa: E402
import train_fp_torch as T  # noqa: E402


def sha(p):
    d = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            d.update(b)
    return d.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", required=True)
    args = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f}s] {s}", flush=True)
    man = json.load(open(os.path.join(args.payload, "MANIFEST.json")))
    ok = {}
    bad = [f for f, v in man["files"].items() if not f.startswith("code/") and sha(os.path.join(args.payload, f)) != v["sha256"]]
    ok["1_payload_data_sha256"] = not bad
    log(f"payload data files: {len(man['files'])} listed, mismatches {bad}")
    data = os.path.join(args.payload, "data")
    tr, va = np.load(os.path.join(data, "train_rows.npy")), np.load(os.path.join(data, "monitor_rows.npy"))
    ref = man["reference"]
    ok["2_row_counts"] = len(tr) == ref["train_spectra"] and len(va) == ref["monitor_spectra"]
    T._load(data)
    z = np.load(os.path.join(data, "exp23_fp_model.npz"))
    P = {k: z[k] for k in z.files}
    fpm = FPModel(P)
    tot, n, Pnp = 0.0, 0, []
    for i in range(0, len(va), 2048):
        X, Y = T.make_batch(va[i:i + 2048])
        zz = fpm.logits(X)
        tot += float(np.mean(np.maximum(zz, 0) - zz * Y + np.log1p(np.exp(-np.abs(zz))))) * len(X)
        n += len(X)
        if i < 8192:
            Pnp.append(1 / (1 + np.exp(-zz.astype(np.float64))))
    bce_np = tot / n
    ok["3_numpy_reproduces_exp23_monitor_bce"] = abs(bce_np - ref["exp23_monitor_bce"]) < 1e-6
    log(f"numpy monitor BCE {bce_np:.8f} vs exp23 {ref['exp23_monitor_bce']:.8f}")
    import torch
    import torch.nn.functional as F
    ok["4a_cuda_available"] = torch.cuda.is_available()
    if ok["4a_cuda_available"]:
        dev = torch.device("cuda")
        log(f"torch {torch.__version__} cuda {torch.version.cuda} gpu {torch.cuda.get_device_name(0)} numpy {np.__version__}")
        dims = [DIM, P["W1"].shape[1], P["W2"].shape[1], NBITS]
        model = T.build(torch, dims, 0.2).to(dev)
        T.set_numpy(model, P)
        back = T.get_numpy(model)
        ok["4b_weight_round_trip_exact"] = all(np.array_equal(back[k], P[k]) for k in P)
        model.eval()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        tot, n, dmax = 0.0, 0, 0.0
        with torch.no_grad():
            for j, i in enumerate(range(0, len(va), 2048)):
                X, Y = T.make_batch(va[i:i + 2048])
                zz = model(torch.from_numpy(X).to(dev))
                tot += float(F.binary_cross_entropy_with_logits(zz, torch.from_numpy(Y).to(dev))) * len(X)
                n += len(X)
                if j < len(Pnp):
                    dmax = max(dmax, float(np.abs(torch.sigmoid(zz.double()).cpu().numpy() - Pnp[j]).max()))
        bce_t = tot / n
        ok["4c_gpu_monitor_bce_matches"] = abs(bce_t - bce_np) < 1e-5
        ok["4d_gpu_probabilities_match"] = dmax < 1e-4
        log(f"GPU monitor BCE {bce_t:.8f} (diff {bce_t - bce_np:+.2e}); max |prob diff| {dmax:.2e}")
    print(json.dumps(ok, indent=2))
    print("ACCEPTANCE", "PASS" if all(ok.values()) else "FAIL", flush=True)
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    main()
