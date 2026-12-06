"""exp29: GPU (PyTorch) training of a contrastive spectrum-molecule joint embedding (JESTR-style) on the HPC payload.

Spectrum tower: casmi.fpmodel encoding -> hidden layers initialised from a fingerprint MLP (e.g. exp25 V3_deep) -> linear projection.
Molecule tower: Morgan-2048 bits -> hidden -> projection. Both L2-normalised; symmetric InfoNCE with a learnable temperature; off-diagonal
pairs of the same molecule (store label) are masked. Batches: half mass-local (one spectrum per molecule per round, sorted by precursor
m/z, consecutive chunks), half random. Epoch selection: lowest monitor InfoNCE (deterministic mass-local monitor batches).
Outputs (in --out): ce_epoch{e}.npz (casmi.cembed format), ckpt_last.pt, history.json; at the end ce_model.npz + training.json, after a
numpy-vs-torch check (casmi.cembed) on monitor spectra/molecules.

Exit codes: 0 done | 75 stopped cleanly before the walltime | 2 refused.
Usage: python hpc/train_contrastive_torch.py --config hpc/configs/<name>.json --payload <payload dir> --out <run dir> [--limit-batches N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import signal
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from casmi.fpmodel import DIM, NBITS, encode  # noqa: E402

G = {}
STOP = {"flag": False}


def _sig(signum, _frame):
    STOP["flag"] = True
    print(f"signal {signum}: stopping at the next epoch boundary", flush=True)


def _init_worker(data_dir):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _load(data_dir)


def _load(data_dir):
    if G:
        return
    for n in ("off", "mz", "w", "pmz", "pos", "acode", "label", "fp"):
        G[n] = np.load(os.path.join(data_dir, f"store_{n}.npy"))
    G["acode"] = G["acode"].astype(np.int64)


def make_batch(idx):
    X = encode(G["off"], G["mz"], G["w"], G["pmz"], G["pos"], G["acode"], idx)
    lab = G["label"][idx].astype(np.int64)
    Y = np.unpackbits(G["fp"][lab], axis=1).astype(np.float32)
    return X, Y, lab


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def mass_local_chunks(rows, label, pmz, rng, size):
    """One spectrum per molecule per round, rounds in order, sorted by precursor m/z within a round; consecutive chunks of `size`."""
    perm = rows[rng.permutation(len(rows))]
    lab = label[perm]
    order = np.argsort(lab, kind="stable")
    sl = lab[order]
    start = np.r_[0, np.flatnonzero(sl[1:] != sl[:-1]) + 1]
    rnd = np.empty(len(perm), np.int64)
    rnd[order] = np.arange(len(perm)) - np.repeat(start, np.diff(np.r_[start, len(perm)]))
    key = np.lexsort((pmz[perm], rnd))
    s = perm[key]
    return [s[i:i + size] for i in range(0, len(s) - size + 1, size)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--payload", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-runtime-hours", type=float, default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit-batches", type=int, default=None)
    args = ap.parse_args()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:8.1f}s] {s}", flush=True)
    for s in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(s, _sig)
    raw = open(args.config, "rb").read()
    cfg = json.loads(raw)
    cfg_sha = hashlib.sha256(raw).hexdigest()
    data = os.path.join(args.payload, "data")
    os.makedirs(args.out, exist_ok=True)
    if not torch.cuda.is_available():
        print("REFUSED: CUDA not available (no silent CPU fallback)", flush=True)
        sys.exit(2)
    dev = torch.device("cuda")
    torch.manual_seed(cfg["seed"])
    env = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "numpy": np.__version__,
           "python": sys.version.split()[0], "host": os.uname().nodename, "job": os.environ.get("PBS_JOBID")}
    log("env " + json.dumps(env))
    _load(data)
    rows_dir = os.path.join(args.payload, cfg["rows_dir"])
    tr, va = np.load(os.path.join(rows_dir, "train_rows.npy")), np.load(os.path.join(rows_dir, "monitor_rows.npy"))
    ri = json.load(open(os.path.join(rows_dir, "rows_info.json")))
    if sha_file(os.path.join(rows_dir, "train_rows.npy")) != ri["train_rows_sha256"]:
        print("REFUSED: train_rows.npy does not match rows_info.json", flush=True)
        sys.exit(2)
    init_p = os.path.normpath(os.path.join(args.payload, cfg["init_spec_npz"]))
    if sha_file(init_p) != cfg["init_spec_sha256"]:
        print(f"REFUSED: {init_p} sha256 differs from the config", flush=True)
        sys.exit(2)
    z = np.load(init_p)
    nW = sum(1 for k in z.files if k.startswith("W"))
    init = [(z[f"W{i}"], z[f"b{i}"]) for i in range(1, nW)]  # hidden layers only (drop the fingerprint output layer)
    label, pmz = G["label"].astype(np.int64), G["pmz"].astype(np.float64)
    log(f"config {cfg['name']} sha {cfg_sha[:12]}; train {len(tr):,} monitor {len(va):,}; init {os.path.basename(init_p)} "
        f"({len(init)} hidden layers)")

    class Tower(nn.Module):
        def __init__(self, dims, dropout, inits=None):
            super().__init__()
            self.lin = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
            self.drop = nn.Dropout(dropout)
            if inits:
                with torch.no_grad():
                    for m, (W, b) in zip(self.lin, inits):
                        m.weight.copy_(torch.from_numpy(np.ascontiguousarray(W.T)))
                        m.bias.copy_(torch.from_numpy(b))

        def forward(self, x):
            for m in self.lin[:-1]:
                x = self.drop(F.relu(m(x)))
            return F.normalize(self.lin[-1](x), dim=1)

    sdims = [DIM] + [W.shape[1] for W, _ in init] + [cfg["embed"]]
    mdims = [NBITS] + list(cfg["mol_hidden"]) + [cfg["embed"]]
    spec = Tower(sdims, cfg["dropout"], init).to(dev)
    mol = Tower(mdims, cfg["dropout"]).to(dev)
    logit_scale = nn.Parameter(torch.tensor(float(np.log(1 / 0.07)), device=dev))
    params = list(spec.parameters()) + list(mol.parameters()) + [logit_scale]
    opt = torch.optim.Adam(params, lr=cfg["lr_schedule"][0][1], betas=(0.9, 0.999), eps=1e-8)

    def lr_for(ep):
        for upto, lr in cfg["lr_schedule"]:
            if ep <= upto:
                return lr
        return cfg["lr_schedule"][-1][1]

    def info_nce(X, Y, lab, train):
        es, em = spec(X), mol(Y)
        s = torch.clamp(logit_scale, max=float(np.log(100.0))).exp()
        L = s * es @ em.T
        same = lab[:, None] == lab[None, :]
        eye = torch.eye(len(lab), dtype=torch.bool, device=dev)
        L = L.masked_fill(same & ~eye, float("-inf"))
        t = torch.arange(len(lab), device=dev)
        loss = (F.cross_entropy(L, t) + F.cross_entropy(L.T, t)) / 2
        acc = (L.argmax(1) == t).float().mean()
        return loss, acc

    hist, start = [], 1
    ck = os.path.join(args.out, "ckpt_last.pt")
    smoke = args.limit_batches is not None
    if os.path.exists(ck) and not smoke:
        st = torch.load(ck, map_location=dev)
        if st["config_sha256"] != cfg_sha:
            print("REFUSED: run directory belongs to a different config", flush=True)
            sys.exit(2)
        spec.load_state_dict(st["spec"]); mol.load_state_dict(st["mol"])
        with torch.no_grad():
            logit_scale.copy_(st["logit_scale"])
        opt.load_state_dict(st["opt"])
        hist, start = st["history"], st["epoch"] + 1
        log(f"resumed after epoch {st['epoch']}")
    log(f"spectrum tower {sdims}, molecule tower {mdims}; {sum(p.numel() for p in params):,} parameters")
    pool = mp.get_context("fork").Pool(args.workers, initializer=_init_worker, initargs=(data,))
    half = cfg["batch"] // 2
    mon_chunks = mass_local_chunks(va, label, pmz, np.random.default_rng(cfg["seed"]), cfg["batch"])

    def monitor():
        spec.eval(); mol.eval()
        tot, acc, n = 0.0, 0.0, 0
        with torch.no_grad():
            for X, Y, lab in pool.imap(make_batch, mon_chunks, chunksize=1):
                l, a = info_nce(torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev), torch.from_numpy(lab).to(dev), False)
                tot += float(l) * len(lab); acc += float(a) * len(lab); n += len(lab)
        spec.train(); mol.train()
        return tot / n, acc / n

    def export():
        P = {}
        for pre, tw in (("S_", spec), ("M_", mol)):
            for i, m in enumerate(tw.lin, 1):
                P[f"{pre}W{i}"] = m.weight.detach().float().cpu().numpy().T.copy()
                P[f"{pre}b{i}"] = m.bias.detach().float().cpu().numpy().copy()
        P["logit_scale"] = np.array(float(logit_scale.detach().cpu()), np.float32)
        return P

    ep_times = [r["epoch_seconds"] for r in hist]
    code = 0
    for ep in range(start, cfg["epochs"] + 1):
        if args.max_runtime_hours and ep_times and args.max_runtime_hours * 3600 - (time.time() - t0) < 1.5 * max(ep_times[-5:]):
            log(f"stopping before epoch {ep}: walltime"); code = 75; break
        if STOP["flag"]:
            code = 75; break
        te = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_for(ep)
        rng = np.random.default_rng(cfg["seed"] + ep)
        loc = mass_local_chunks(tr, label, pmz, rng, half)
        rnd = tr[rng.permutation(len(tr))]
        nb_ep = len(loc) // 2
        loc = [loc[i] for i in rng.permutation(len(loc))[:nb_ep]]
        chunks = [np.concatenate([loc[i], rnd[i * half:(i + 1) * half]]) for i in range(nb_ep)]
        run, racc, nb = 0.0, 0.0, 0
        for X, Y, lab in pool.imap(make_batch, chunks, chunksize=1):
            loss, acc = info_nce(torch.from_numpy(X).to(dev, non_blocking=True), torch.from_numpy(Y).to(dev, non_blocking=True),
                                 torch.from_numpy(lab).to(dev), True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += float(loss); racc += float(acc); nb += 1
            if nb % 200 == 0:
                log(f"epoch {ep} batch {nb}/{nb_ep} loss {run / nb:.4f} acc {racc / nb:.4f} scale {float(logit_scale.exp()):.1f}")
            if smoke and nb >= args.limit_batches:
                break
        if smoke:
            el = time.time() - te
            log(f"smoke: {nb} batches in {el:.1f}s -> estimated epoch {el / nb * nb_ep / 60:.1f} min; loss {run / nb:.4f}")
            ml, ma = monitor()
            log(f"smoke monitor loss {ml:.4f} acc {ma:.4f}; nothing written")
            pool.terminate()
            return
        ml, ma = monitor()
        hist.append({"epoch": ep, "lr": lr_for(ep), "train_loss": run / nb, "train_acc": racc / nb, "monitor_loss": ml, "monitor_acc": ma,
                     "logit_scale": float(logit_scale.detach().exp()), "epoch_seconds": round(time.time() - te, 1)})
        ep_times.append(hist[-1]["epoch_seconds"])
        log("epoch " + json.dumps(hist[-1]))
        f = os.path.join(args.out, f"ce_epoch{ep}.npz")
        np.savez(f + ".tmp.npz", **export())
        os.replace(f + ".tmp.npz", f)
        torch.save({"config_sha256": cfg_sha, "epoch": ep, "history": hist, "spec": spec.state_dict(), "mol": mol.state_dict(),
                    "logit_scale": logit_scale.detach(), "opt": opt.state_dict()}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        json.dump({"config": cfg, "config_sha256": cfg_sha, "env": env, "history": hist}, open(os.path.join(args.out, "history.json"), "w"),
                  indent=2)
    if code != 0 or len(hist) != cfg["epochs"]:
        pool.terminate()
        sys.exit(code)
    best = min(hist, key=lambda r: (r["monitor_loss"], r["epoch"]))["epoch"]
    zb = np.load(os.path.join(args.out, f"ce_epoch{best}.npz"))
    P = {k: zb[k] for k in zb.files}
    # numpy (casmi.cembed) vs torch on monitor spectra/molecules, with the selected weights
    from casmi.cembed import CEModel
    with torch.no_grad():
        for pre, tw in (("S_", spec), ("M_", mol)):
            for i, m in enumerate(tw.lin, 1):
                m.weight.copy_(torch.from_numpy(np.ascontiguousarray(P[f"{pre}W{i}"].T)).to(dev))
                m.bias.copy_(torch.from_numpy(P[f"{pre}b{i}"]).to(dev))
    spec.eval(); mol.eval()
    X, Y, _ = make_batch(np.sort(va)[:2048])
    with torch.no_grad():
        ts, tm = spec(torch.from_numpy(X).to(dev)).cpu().numpy(), mol(torch.from_numpy(Y).to(dev)).cpu().numpy()
    cm = CEModel(P)
    d = max(float(np.abs(cm.embed_spectra(X) - ts).max()), float(np.abs(cm.embed_molecules(Y) - tm).max()))
    pool.terminate()
    log(f"numpy vs torch max abs embedding difference {d:.2e}")
    if d >= 1e-4:
        print("REFUSED: numpy forward pass differs from torch", flush=True)
        sys.exit(2)
    np.savez(os.path.join(args.out, "ce_model.npz"), **P)
    out = {"config": cfg, "config_sha256": cfg_sha, "env": env, "history": hist, "selected_epoch": best, "numpy_torch_max_abs_diff": d,
           "ce_model_sha256": sha_file(os.path.join(args.out, "ce_model.npz"))}
    json.dump(out, open(os.path.join(args.out, "training.json"), "w"), indent=2)
    log(f"selected epoch {best}; done")
    sys.exit(0)


if __name__ == "__main__":
    main()
