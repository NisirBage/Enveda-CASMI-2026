"""GPU (PyTorch) training of a spectrum -> Morgan-2048 fingerprint MLP on the HPC payload (hpc/export_fp_payload.py).

Same inputs, targets, training/monitor rows, loss and Adam settings as exp22's numpy trainer. Inputs are encoded on the CPU with
casmi.fpmodel.encode (identical to deployment) by worker processes. Architecture, epochs and schedule come from a JSON config.
Outputs (in --out): fp_epoch{e}.npz (weights in casmi.fpmodel.FPModel format: W = torch weight transposed), ckpt_last.pt (resume),
history.json, and at the end fp_model.npz (lowest monitor BCE) + training.json.

Exit codes: 0 done | 75 stopped cleanly before the walltime (resubmit the same job to resume) | 2 refused (config/data mismatch).
Usage (on the cluster):  python hpc/train_fp_torch.py --config hpc/configs/<name>.json --payload <payload dir> --out <run dir>
                         [--max-runtime-hours 5.5] [--limit-batches N]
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
sys.path.insert(0, os.path.join(HERE, ".."))  # payload layout: code/casmi, code/hpc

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
    Y = np.unpackbits(G["fp"][G["label"][idx]], axis=1).astype(np.float32)
    return X, Y


def numpy_init(dims, seed):
    """He init as casmi.fpmodel.FPModel.init (default_rng(seed); hidden sqrt(2/fan_in), output sqrt(1/fan_in)), any depth."""
    rng = np.random.default_rng(seed)
    P = {}
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:]), 1):
        s = np.sqrt((2.0 if i < len(dims) - 1 else 1.0) / a)
        P[f"W{i}"] = (rng.standard_normal((a, b)) * s).astype(np.float32)
        P[f"b{i}"] = np.zeros(b, np.float32)
    return P


def build(torch, dims, dropout):
    nn = torch.nn
    layers = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            layers += [nn.ReLU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers)


def linears(model):
    import torch
    return [m for m in model if isinstance(m, torch.nn.Linear)]


def set_numpy(model, P):
    import torch
    with torch.no_grad():
        for i, m in enumerate(linears(model), 1):
            m.weight.copy_(torch.from_numpy(np.ascontiguousarray(P[f"W{i}"].T)))
            m.bias.copy_(torch.from_numpy(P[f"b{i}"]))


def get_numpy(model):
    P = {}
    for i, m in enumerate(linears(model), 1):
        P[f"W{i}"] = m.weight.detach().float().cpu().numpy().T.copy()
        P[f"b{i}"] = m.bias.detach().float().cpu().numpy().copy()
    return P


def lr_for(cfg, ep):
    for upto, lr in cfg["lr_schedule"]:
        if ep <= upto:
            return lr
    return cfg["lr_schedule"][-1][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--payload", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-runtime-hours", type=float, default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit-batches", type=int, default=None, help="smoke/timing test: N batches of epoch 1, nothing final written")
    args = ap.parse_args()
    import torch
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
    rows_dir = os.path.join(args.payload, cfg["rows_dir"]) if cfg.get("rows_dir") else data  # e.g. exp25's extended leakage block
    tr, va = np.load(os.path.join(rows_dir, "train_rows.npy")), np.load(os.path.join(rows_dir, "monitor_rows.npy"))
    rinfo = os.path.join(rows_dir, "rows_info.json")
    if os.path.exists(rinfo):
        ri = json.load(open(rinfo))
        if hashlib.sha256(open(os.path.join(rows_dir, "train_rows.npy"), "rb").read()).hexdigest() != ri["train_rows_sha256"]:
            print("REFUSED: train_rows.npy does not match rows_info.json", flush=True)
            sys.exit(2)
    log(f"config {cfg['name']} sha {cfg_sha[:12]}; train {len(tr):,} monitor {len(va):,}")
    dims = [DIM] + list(cfg["hidden"]) + [NBITS]
    model = build(torch, dims, cfg["dropout"]).to(dev)
    if cfg.get("init_npz"):
        z = np.load(os.path.join(args.payload, cfg["init_npz"]))
        set_numpy(model, {k: z[k] for k in z.files})
        log(f"initialised from {cfg['init_npz']}")
    else:
        set_numpy(model, numpy_init(dims, cfg["seed"]))
    opt = torch.optim.Adam(model.parameters(), lr=lr_for(cfg, 1), betas=(0.9, 0.999), eps=1e-8,
                           weight_decay=cfg.get("weight_decay", 0.0))
    hist, start = [], 1
    ck = os.path.join(args.out, "ckpt_last.pt")
    smoke = args.limit_batches is not None
    if os.path.exists(ck) and not smoke:
        st = torch.load(ck, map_location=dev)
        if st["config_sha256"] != cfg_sha:
            print("REFUSED: run directory belongs to a different config", flush=True)
            sys.exit(2)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        hist, start = st["history"], st["epoch"] + 1
        log(f"resumed after epoch {st['epoch']}")
    nparams = sum(p.numel() for p in model.parameters())
    log(f"model {dims} ({nparams:,} parameters)")
    ctx = mp.get_context("fork")
    pool = ctx.Pool(args.workers, initializer=_init_worker, initargs=(data,))

    def batches(idx_all, bs):
        chunks = [idx_all[i:i + bs] for i in range(0, len(idx_all), bs)]
        return pool.imap(make_batch, chunks, chunksize=1)

    def monitor():
        model.eval()
        tot, m, tani = 0.0, 0, []
        with torch.no_grad():
            for X, Y in batches(va, 4096):
                X, Y = torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev)
                z = model(X)
                tot += float(F.binary_cross_entropy_with_logits(z, Y, reduction="mean")) * len(X)
                m += len(X)
                P = (z > 0).float()
                inter = (P * Y).sum(1)
                tani.append((inter / torch.clamp(P.sum(1) + Y.sum(1) - inter, min=1)).cpu().numpy())
        model.train()
        return tot / m, float(np.concatenate(tani).mean())

    ep_times = [r["epoch_seconds"] for r in hist]
    code = 0
    for ep in range(start, cfg["epochs"] + 1):
        if args.max_runtime_hours and ep_times:
            left = args.max_runtime_hours * 3600 - (time.time() - t0)
            if left < 1.5 * max(ep_times[-5:]):
                log(f"stopping before epoch {ep}: {left:.0f}s left < 1.5 x recent epoch time")
                code = 75
                break
        if STOP["flag"]:
            code = 75
            break
        te = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_for(cfg, ep)
        order = tr[np.random.default_rng(cfg["seed"] + ep).permutation(len(tr))]
        run, nb = 0.0, 0
        nbt = -(-len(order) // cfg["batch"])
        for X, Y in batches(order, cfg["batch"]):
            X, Y = torch.from_numpy(X).to(dev, non_blocking=True), torch.from_numpy(Y).to(dev, non_blocking=True)
            loss = F.binary_cross_entropy_with_logits(model(X), Y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += float(loss)
            nb += 1
            if nb % 500 == 0:
                log(f"epoch {ep} batch {nb}/{nbt} train BCE {run / nb:.5f}")
            if smoke and nb >= args.limit_batches:
                break
        el = time.time() - te
        if smoke:
            log(f"smoke: {nb} batches in {el:.1f}s -> estimated epoch {el / nb * nbt / 60:.1f} min (train BCE {run / nb:.5f})")
            mb, mt = monitor()
            log(f"smoke monitor BCE {mb:.5f} tanimoto {mt:.4f}; nothing written")
            pool.terminate()
            return
        mb, mt = monitor()
        hist.append({"epoch": ep, "lr": lr_for(cfg, ep), "train_bce": run / nb, "monitor_bce": mb, "monitor_tanimoto_thresholded": mt,
                     "epoch_seconds": round(time.time() - te, 1)})
        ep_times.append(hist[-1]["epoch_seconds"])
        log("epoch " + json.dumps(hist[-1]))
        f = os.path.join(args.out, f"fp_epoch{ep}.npz")
        np.savez(f + ".tmp.npz", **get_numpy(model))
        os.replace(f + ".tmp.npz", f)
        torch.save({"config_sha256": cfg_sha, "epoch": ep, "history": hist, "model": model.state_dict(), "opt": opt.state_dict()},
                   ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        json.dump({"config": cfg, "config_sha256": cfg_sha, "env": env, "history": hist}, open(os.path.join(args.out, "history.json"), "w"),
                  indent=2)
    pool.terminate()
    if code == 0 and len(hist) == cfg["epochs"]:
        best = min(hist, key=lambda r: (r["monitor_bce"], r["epoch"]))["epoch"]
        z = np.load(os.path.join(args.out, f"fp_epoch{best}.npz"))
        np.savez(os.path.join(args.out, "fp_model.npz"), **{k: z[k] for k in z.files})
        out = {"config": cfg, "config_sha256": cfg_sha, "env": env, "history": hist, "selected_epoch": best,
               "fp_model_sha256": hashlib.sha256(open(os.path.join(args.out, "fp_model.npz"), "rb").read()).hexdigest(),
               "parameters": nparams}
        json.dump(out, open(os.path.join(args.out, "training.json"), "w"), indent=2)
        log(f"selected epoch {best}; done")
    sys.exit(code)


if __name__ == "__main__":
    main()
