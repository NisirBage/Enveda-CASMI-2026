"""exp23: continue exp22's fingerprint MLP from epoch 8 to epoch 20 (experiments/exp23/config.json). Otherwise exp22: train the spectrum -> Morgan fingerprint MLP (numpy, float32) exactly as config.json "fingerprint_model".

Inputs: data/processed/exp22/store_*.npy (run.py --stage store), fp_block.json (run.py --stage sets), spectra_meta (row -> key).
Outputs: data/processed/exp22/fp_epoch{e}.npz (+ Adam state, for resume), fp_model.npz (lowest monitor BCE),
experiments/exp22/fp_training.json.
Usage:  .venv/Scripts/python experiments/exp22/train_fp.py [--epochs 8] [--limit-batches N (smoke test; writes nothing final)]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
CACHE = "data/processed/exp23"
C22 = "data/processed/exp22"  # store, block and the epoch-8 starting point
SEED = 20261116
BATCH, DROP = 512, 0.2


def h(s: str) -> int:
    return int.from_bytes(hashlib.sha1(s.encode()).digest()[:8], "big")


def bce_logits(z, y):
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--limit-batches", type=int, default=None)
    args = ap.parse_args()
    os.chdir(ROOT)
    from casmi.evaluation import peak_memory_mb
    from casmi.fpmodel import FPModel, encode

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:8.1f}s] {s}  (peak {peak_memory_mb():.0f} MB)", flush=True)
    cfg_sha = hashlib.sha256(open(os.path.join(HERE, "config.json"), "rb").read()).hexdigest()
    S = {n: np.load(os.path.join(C22, f"store_{n}.npy"), mmap_mode="r") for n in ("off", "mz", "w", "pmz", "pos", "acode", "label")}
    off = np.asarray(S["off"])
    pmz, pos, acode, label = (np.asarray(S[n]) for n in ("pmz", "pos", "acode", "label"))
    acode = acode.astype(np.int64)
    mz, w = np.asarray(S["mz"]), np.asarray(S["w"])
    fpt = np.load(os.path.join(C22, "store_fp.npy"))
    sm = pq.read_table("data/interim/spectra_meta.parquet", columns=["row_id", "scoring_ik14"])
    rid = sm["row_id"].to_numpy()
    assert np.array_equal(rid, np.arange(len(rid))) and len(rid) == len(off) - 1
    keys = sm["scoring_ik14"].to_pylist()
    del sm
    blk = json.load(open(os.path.join(C22, "fp_block.json")))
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
    info = {"config_sha256": cfg_sha, "eligible_spectra": int(ok.sum()), "molecules": len(by_key), "train_spectra": int(len(tr)),
            "monitor_spectra": int(len(va)), "blocked_keys": len(bkeys), "blocked_rows": int(len(brows))}
    log("data " + json.dumps(info))
    del ok, keys, by_key

    def batch(idx):
        X = encode(off, mz, w, pmz, pos, acode, idx)
        Y = np.unpackbits(fpt[label[idx]], axis=1).astype(np.float32)
        return X, Y

    def monitor(model):
        tot, m, tani = 0.0, 0, []
        for i in range(0, len(va), 2048):
            X, Y = batch(va[i:i + 2048])
            z = model.logits(X)
            tot += bce_logits(z, Y) * len(X)
            m += len(X)
            P = (z > 0).astype(np.float32)
            inter = (P * Y).sum(1)
            tani.append(inter / np.maximum(P.sum(1) + Y.sum(1) - inter, 1))
        return tot / m, float(np.concatenate(tani).mean())

    model = FPModel.init(SEED)
    P = model.p
    names = ["W1", "b1", "W2", "b2", "W3", "b3"]
    M = {k: np.zeros_like(P[k]) for k in names}
    V = {k: np.zeros_like(P[k]) for k in names}
    step = 0
    hist = []
    start = 1
    smoke = args.limit_batches is not None
    if not smoke:
        for e in range(args.epochs, 0, -1):
            f = os.path.join(CACHE if e > 8 else C22, f"fp_epoch{e}.npz")
            if os.path.exists(f) and os.path.exists(f + ".json"):
                z = np.load(f)
                for k in names:
                    P[k], M[k], V[k] = z[k], z["m_" + k], z["v_" + k]
                st = json.load(open(f + ".json"))
                step, hist, start = st["step"], st["history"], e + 1
                log(f"resumed after epoch {e}")
                break
    for ep in range(start, args.epochs + 1):
        lr = 1e-3 if ep <= 6 else (3e-4 if ep <= 16 else 1e-4)
        order = tr[np.random.default_rng(SEED + ep).permutation(len(tr))]
        drng = np.random.default_rng(SEED + 1000 + ep)
        run, nb = 0.0, 0
        for b0 in range(0, len(order), BATCH):
            if smoke and nb >= args.limit_batches:
                break
            X, Y = batch(order[b0:b0 + BATCH])
            B = len(X)
            z1 = X @ P["W1"] + P["b1"]
            d1 = (drng.random(z1.shape, dtype=np.float32) >= DROP).astype(np.float32) / (1 - DROP)
            h1 = np.maximum(z1, 0) * d1
            z2 = h1 @ P["W2"] + P["b2"]
            d2 = (drng.random(z2.shape, dtype=np.float32) >= DROP).astype(np.float32) / (1 - DROP)
            h2 = np.maximum(z2, 0) * d2
            z3 = h2 @ P["W3"] + P["b3"]
            run += bce_logits(z3, Y)
            nb += 1
            g3 = ((1.0 / (1.0 + np.exp(-z3))) - Y) / np.float32(B * Y.shape[1])
            G = {"W3": h2.T @ g3, "b3": g3.sum(0)}
            g2 = (g3 @ P["W3"].T) * d2 * (z2 > 0)
            G["W2"], G["b2"] = h1.T @ g2, g2.sum(0)
            g1 = (g2 @ P["W2"].T) * d1 * (z1 > 0)
            G["W1"], G["b1"] = X.T @ g1, g1.sum(0)
            step += 1
            c1, c2 = 1 - 0.9 ** step, 1 - 0.999 ** step
            for k in names:
                M[k] = 0.9 * M[k] + 0.1 * G[k]
                V[k] = 0.999 * V[k] + 0.001 * G[k] * G[k]
                P[k] = (P[k] - lr * (M[k] / c1) / (np.sqrt(V[k] / c2) + 1e-8)).astype(np.float32)
            if nb % 500 == 0:
                log(f"epoch {ep} batch {nb}/{-(-len(order) // BATCH)} train BCE {run / nb:.5f}")
        mb, mt = monitor(model)
        hist.append({"epoch": ep, "lr": lr, "train_bce": run / max(nb, 1), "monitor_bce": mb, "monitor_tanimoto_thresholded": mt,
                     "seconds": round(time.time() - t0, 1)})
        log("epoch " + json.dumps(hist[-1]))
        if smoke:
            break
        f = os.path.join(CACHE, f"fp_epoch{ep}.npz")
        np.savez(f + ".tmp.npz", **{k: P[k] for k in names}, **{"m_" + k: M[k] for k in names}, **{"v_" + k: V[k] for k in names})
        os.replace(f + ".tmp.npz", f)
        json.dump({"step": step, "history": hist}, open(f + ".json", "w"))
    if smoke:
        log("smoke test done (nothing written)")
        return
    best = min(hist, key=lambda r: (r["monitor_bce"], r["epoch"]))["epoch"]
    z = np.load(os.path.join(CACHE if best > 8 else C22, f"fp_epoch{best}.npz"))
    FPModel({k: z[k] for k in names}).save(os.path.join(CACHE, "fp_model.npz"))
    out = {**info, "history": hist, "selected_epoch": best,
           "fp_model_sha256": hashlib.sha256(open(os.path.join(CACHE, "fp_model.npz"), "rb").read()).hexdigest(),
           "runtime_seconds": round(time.time() - t0, 1), "peak_memory_mb": round(peak_memory_mb(), 1), "numpy": np.__version__}
    json.dump(out, open(os.path.join(HERE, "fp_training.json"), "w"), indent=2)
    log(f"selected epoch {best}; done")


if __name__ == "__main__":
    main()
