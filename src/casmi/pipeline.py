"""End-to-end offline predictor: test spectra -> up to 25 ranked SMILES per molecule_id.

This implements the exp02 system (the current best validated configuration):
  1. Neutral mass per molecule = median over its spectra of (precursor_mz - adduct shift).
  2. Candidates = training structures (one per scoring IK14) within `ppm_window` of that mass.
  3. Score = mean over the molecule's spectra of the max weighted spectral-entropy similarity against the candidate's
     same-ion-mode reference spectra (|precursor_error_ppm| <= 20, up to 16 per candidate and mode, test adducts first).
  4. Ties are broken by |ppm| and then a deterministic hash. The list is padded to 25 with the next-nearest-mass structures,
     because extra guesses can't lower MRR.

Dependencies: numpy and pyarrow only. RDKit is NOT needed here; that matters on Kaggle, where RDKit isn't in the image.
Structure identity comes from a precomputed map (normalized_smiles -> scoring_ik14, exact_mass) built under the scorer's RDKit pin.
"""

from __future__ import annotations

import gc
import hashlib
import math
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from casmi.adducts import ADDUCT_SHIFT, neutral_mass
from casmi.spectra import clean_spectrum, entropy_similarity, entropy_weight

MAX_GUESSES = 25
FALLBACK_SHIFT = {"positive": ADDUCT_SHIFT["[M+H]+"], "negative": ADDUCT_SHIFT["[M-H]-"]}


@dataclass(frozen=True)
class PipelineConfig:
    ppm_window: float = 10.0
    ref_max_abs_ppm: float = 20.0
    max_ref_per_candidate_mode: int = 16
    min_rel_intensity: float = 0.01
    max_peaks: int = 50
    precursor_margin: float = 1.6
    fragment_tol: float = 0.01
    seed: int = 20261116


def _h(key: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha1(f"{seed}:{key}".encode()).digest()[:8], "big")


def _neutral(mz, adduct, mode) -> float:
    m = neutral_mass(mz, adduct)
    if math.isnan(m) and mz is not None and mode in FALLBACK_SHIFT:  # unknown adduct: assume protonated/deprotonated
        m = mz - FALLBACK_SHIFT[mode]
    return m


def predict(
    test: pa.Table,
    train_path: str,
    structure_map_path: str,
    cfg: PipelineConfig = PipelineConfig(),
    reference_row_mask=None,
    log=print,
) -> dict[str, list[str]]:
    """Return {molecule_id: [smiles, ...]} (1..25 guesses each, best first).

    test: table with molecule_id, ms2_mzs, ms2_normalized_intensities, adduct, ionization_mode, precursor_mz.
    reference_row_mask: optional callable(row_id: np.ndarray, scoring_ik14: pa.Array) -> bool mask over train rows
                        (validation only: hides the query molecules' held-out spectra).
    """
    t0 = time.time()
    say = lambda msg: log(f"[{time.time()-t0:7.1f}s] {msg}")

    # ---- reference metadata ----------------------------------------------------------------------
    smap = pq.read_table(structure_map_path, columns=["normalized_smiles", "scoring_ik14", "exact_mass"])
    meta = pq.read_table(train_path, columns=["normalized_smiles", "ionization_mode", "adduct", "precursor_error_ppm"],
                         read_dictionary=["ionization_mode", "adduct"]).unify_dictionaries().combine_chunks()
    n_train = meta.num_rows
    sidx = pc.index_in(meta["normalized_smiles"], value_set=smap["normalized_smiles"])
    if pc.sum(pc.is_null(sidx)).as_py():
        raise ValueError("training SMILES missing from the structure map; rebuild it for this train.parquet")
    sidx = sidx.to_numpy(zero_copy_only=False).astype(np.int64)
    meta = meta.drop_columns(["normalized_smiles"])
    s_key = smap["scoring_ik14"].to_pylist()
    s_mass = smap["exact_mass"].to_numpy()
    s_smiles = smap["normalized_smiles"].to_pylist()
    del smap

    ok = np.ones(n_train, dtype=bool)
    if reference_row_mask is not None:
        ok &= reference_row_mask(np.arange(n_train, dtype=np.int64), pa.array([s_key[i] for i in sidx]))
    say(f"train metadata: {n_train:,} spectra, {int(ok.sum()):,} usable as reference")

    # candidate pool: one entry per scoring key; representative = source SMILES with most reference spectra
    ref_rows = np.flatnonzero(ok)
    cnt = np.bincount(sidx[ref_rows], minlength=len(s_key))
    best_struct: dict[str, int] = {}
    for si in np.flatnonzero(cnt):
        k = s_key[si]
        b = best_struct.get(k)
        if b is None or cnt[si] > cnt[b] or (cnt[si] == cnt[b] and s_smiles[si] < s_smiles[b]):
            best_struct[k] = si
    pool = sorted((float(s_mass[si]), k) for k, si in best_struct.items())
    pool_mass = [m for m, _ in pool]
    pool_keys = [k for _, k in pool]
    key_mass = {k: m for m, k in pool}
    say(f"candidate pool: {len(pool_keys):,} structures")

    # ---- test molecules --------------------------------------------------------------------------
    mol_ids = test["molecule_id"].to_pylist()
    modes = test["ionization_mode"].to_pylist()
    qspec: dict[str, list[tuple[int, str]]] = {}
    nm: dict[str, list[float]] = {}
    for i, (mid, mz, ad, mode) in enumerate(zip(mol_ids, test["precursor_mz"].to_pylist(),
                                               test["adduct"].to_pylist(), modes)):
        qspec.setdefault(mid, []).append((i, mode))
        nm.setdefault(mid, []).append(_neutral(mz, ad, mode))
    est = {m: (float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")) for m, v in nm.items()}

    def window(m: float, ppm_w: float) -> list[str]:
        lo, hi = m * (1 - ppm_w * 1e-6), m * (1 + ppm_w * 1e-6)
        return pool_keys[bisect_left(pool_mass, lo):bisect_right(pool_mass, hi)]

    cands = {mid: (window(m, cfg.ppm_window) if math.isfinite(m) else []) for mid, m in est.items()}
    need_modes: dict[str, set[str]] = {}
    for mid, cs in cands.items():
        ms = {md for _, md in qspec[mid]}
        for c in cs:
            need_modes.setdefault(c, set()).update(ms)
    say(f"{len(qspec)} test molecules, {sum(map(len, cands.values()))} candidate slots, {len(need_modes)} distinct candidates")

    # ---- select reference spectra for candidates --------------------------------------------------
    test_adducts = set(ADDUCT_SHIFT)
    err = meta["precursor_error_ppm"].to_numpy(zero_copy_only=False)
    ok &= np.isnan(err) | (np.abs(err) <= cfg.ref_max_abs_ppm)
    need_struct = np.zeros(len(s_key), dtype=bool)
    for si, k in enumerate(s_key):
        if k in need_modes:
            need_struct[si] = True
    rows = np.flatnonzero(ok & need_struct[sidx])
    r_mode = pc.take(meta["ionization_mode"], pa.array(rows)).to_pylist()
    r_add = pc.take(meta["adduct"], pa.array(rows)).to_pylist()
    buckets: dict[tuple[str, str], list] = {}
    for r, md, ad in zip(rows.tolist(), r_mode, r_add):
        k = s_key[sidx[r]]
        if md in need_modes[k]:
            buckets.setdefault((k, md), []).append((ad not in test_adducts, _h(str(r), cfg.seed), r))
    sel = {kk: [r for *_, r in sorted(v)[: cfg.max_ref_per_candidate_mode]] for kk, v in buckets.items()}
    del meta, err, rows, r_mode, r_add, buckets
    gc.collect()
    needed = np.array(sorted({r for v in sel.values() for r in v}), dtype=np.int64)
    say(f"selected {len(needed):,} reference spectra")

    # ---- stream peaks ---------------------------------------------------------------------------
    def cur(mzs, its, pmz):
        mz, it = clean_spectrum(mzs or [], its or [], pmz, min_rel_intensity=cfg.min_rel_intensity,
                                max_peaks=cfg.max_peaks, precursor_margin=cfg.precursor_margin)
        return mz, entropy_weight(it)

    peaks: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    pf = pq.ParquetFile(train_path, memory_map=True, pre_buffer=False, buffer_size=8 << 20)
    start = 0
    for rg in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg).num_rows
        lo, hi = np.searchsorted(needed, [start, start + n_rg])
        pos = start
        start += n_rg
        if hi == lo:
            continue
        for batch in pf.iter_batches(batch_size=4096, row_groups=[rg],
                                     columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]):
            a, b = np.searchsorted(needed, [pos, pos + batch.num_rows])
            if b > a:
                sub = batch.take(pa.array(needed[a:b] - pos))
                for r, mzs, its, pmz in zip(needed[a:b].tolist(), sub.column(0).to_pylist(),
                                            sub.column(1).to_pylist(), sub.column(2).to_pylist()):
                    peaks[r] = cur(mzs, its, pmz)
            pos += batch.num_rows
    qpeaks = [cur(m, i, p) for m, i, p in zip(test["ms2_mzs"].to_pylist(), test["ms2_normalized_intensities"].to_pylist(),
                                             test["precursor_mz"].to_pylist())]
    say(f"loaded peaks for {len(peaks):,} reference and {len(qpeaks):,} test spectra")

    # ---- score, rank, pad -----------------------------------------------------------------------
    out: dict[str, list[str]] = {}
    for mid in qspec:
        m = est[mid]
        score = {}
        for c in cands[mid]:
            per_q = []
            for qi, md in qspec[mid]:
                qmz, qw = qpeaks[qi]
                best = 0.0
                for r in sel.get((c, md), ()):
                    rmz, rw = peaks[r]
                    s = entropy_similarity(qmz, qw, rmz, rw, cfg.fragment_tol)
                    if s > best:
                        best = s
                per_q.append(best)
            score[c] = float(np.mean(per_q))
        tb = lambda c: (abs(m - key_mass[c]) / m if math.isfinite(m) else 0.0, _h(c, cfg.seed))
        ranked = sorted(cands[mid], key=lambda c: (-score[c], *tb(c)))
        if len(ranked) < MAX_GUESSES and pool_keys:
            # pad with next-nearest-mass structures outside the window (no penalty for wrong guesses)
            have = set(ranked)
            ref_m = m if math.isfinite(m) else pool_mass[len(pool_mass) // 2]
            j = bisect_left(pool_mass, ref_m)
            lo, hi = j - 1, j
            while len(ranked) < MAX_GUESSES and (lo >= 0 or hi < len(pool_keys)):
                take_hi = lo < 0 or (hi < len(pool_keys) and abs(pool_mass[hi] - ref_m) <= abs(pool_mass[lo] - ref_m))
                k = pool_keys[hi] if take_hi else pool_keys[lo]
                if take_hi:
                    hi += 1
                else:
                    lo -= 1
                if k not in have:
                    have.add(k)
                    ranked.append(k)
        out[mid] = [s_smiles[best_struct[k]] for k in ranked[:MAX_GUESSES]]
    say(f"ranked {len(out)} molecules")
    return out


def write_submission(pred: dict[str, list[str]], molecule_ids, path: str) -> None:
    """Write submission.csv with exactly one row per molecule_id, in the given order. SMILES never contain ',' or ';'."""
    import csv

    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        for mid in molecule_ids:
            guesses = pred.get(mid) or ["C"]
            for g in guesses:
                if "," in g or ";" in g:
                    raise ValueError(f"bad SMILES for {mid}: {g!r}")
            w.writerow([mid, ";".join(guesses[:MAX_GUESSES])])
