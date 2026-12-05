# casmi26 on the Rachel GPU cluster

This uses the same software as the steganography project (EXP02), taken from its job logs:
- Rachel PBS, queue `gpu`, NVIDIA L40 (48 GB);
- the `/apps/anaconda3` env `deeplearning`, plus the existing venv `~/envs/exp02` (Python 3.11.13, torch 2.4.1+cu121);
- the same `#PBS` lines as `rachel_train_one.sh`.

On the cluster, casmi26 needs only numpy and torch, so **nothing is installed**. Candidate scoring, RDKit, reranker CV and evaluation
stay on the local machine. Only the expensive part, the fingerprint-model training, runs on the GPU.

## What is in the payload (`hpc/export_fp_payload.py`, run locally)
- `data/`:
  - exp22's cleaned-spectrum store, 2.54M spectra;
  - the exact exp22/exp23 training and monitor rows (1,805,456 / 36,868; leakage block applied);
  - exp23's weights, used as a reference.
- `code/`:
  - `casmi/fpmodel.py` and its two dependencies; the encoding is identical to deployment;
  - `hpc/` (this folder).
- `MANIFEST.json`: the sha256 of every file, plus reference numbers.

## Steps (you run these; Claude does not log in)
1. **Locally:** `.venv\Scripts\python hpc\export_fp_payload.py`, then pack `data/processed/hpc_payload_fp` into `casmi26_hpc_fp.tgz`.
2. Copy it to Rachel and extract it to `~/casmi26/hpc_payload_fp`.
3. **Acceptance** (about 15 min, 1 h walltime): `cd ~/casmi26/hpc_payload_fp/code && qsub hpc/rachel_acceptance.sh`. It passes only
   if all of these hold:
   - the data hashes match;
   - numpy reproduces exp23's monitor BCE;
   - the GPU matches numpy (BCE within 1e-5, probabilities within 1e-4);
   - the weight round trip is exact.

   It then times 300 training batches.
4. **Training:** `qsub -v CFG=hpc/configs/<name>.json hpc/rachel_train_fp.sh`.
   - It stops cleanly at an epoch boundary before the 6 h walltime (exit 75) and resubmits itself, at most 6 times.
   - Outputs go to `~/casmi26/runs/<name>/`: `fp_epoch*.npz`, `history.json`, `ckpt_last.pt`, and at the end `fp_model.npz` and
     `training.json`.
5. Copy `fp_model.npz`, `training.json` and `history.json` back. They load directly in `casmi.fpmodel.FPModel`, at any depth, so the
   local reranker evaluation and the deployment work unchanged.

## Rules carried over
- A config is a pre-registered artifact. A run directory refuses to resume under a different config (sha256 check).
- There is no silent CPU fallback: the job refuses to run without CUDA.
- A new scientific run needs its own pre-registration in `experiments/expNN/config.json` before training. The fingerprint line is
  closed on E8 (exp23), so a new evaluation design is required.
- `ngpus=0` in `select` is copied from the EXP02 scripts that ran on the L40. Ask the administrator if it should be `ngpus=1`.
