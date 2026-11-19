"""sub002 predictor (exp05): class-1 spectral matching merged with analog-transfer ranking of COCONUT candidates.

Per test molecule:
  1. Neutral mass = median over its spectra of (precursor_mz - adduct shift).
  2. Training candidates within `ppm_window`: s1 = mean over the molecule's spectra of the max weighted-entropy similarity
     against the candidate's same-mode reference spectra (exp02).
  3. COCONUT candidates within `ppm_window` (one per fast InChIKey14), minus any whose key equals a training candidate's
     standard InChIKey14: s2 = sum_k s_k * Tanimoto(c, n_k) / sum_k s_k over the top-k spectral neighbours from a
     whole-library fragment-index search (exp04 analog_wmean).
  4. merge(): score s1 for training candidates and lambda * s2 for COCONUT ones. Ties are broken by |ppm| and then a hash.
     The top 25 are kept, padded with next-nearest-mass training structures.

Dependencies: numpy + pyarrow only. Fingerprints come precomputed (scripts/build_submission_assets.py).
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
from casmi.fragindex import FragmentIndex
from casmi.spectra import clean_spectrum, entropy_similarity, entropy_weight

MAX_GUESSES = 25
FP_BYTES = 256
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)
FALLBACK_SHIFT = {"positive": ADDUCT_SHIFT["[M+H]+"], "negative": ADDUCT_SHIFT["[M-H]-"]}


@dataclass(frozen=True)
class Config:
    ppm_window: float = 10.0
    ref_max_abs_ppm: float = 20.0
    max_ref_per_candidate_mode: int = 16
    nb_ref_per_molecule_mode: int = 2
    nb_query_peaks: int = 50
    nb_ref_peaks: int = 20
    k_neighbours: int = 10
    min_rel_intensity: float = 0.01
    max_peaks: int = 50
    precursor_margin: float = 1.6
    fragment_tol: float = 0.01
    lam: float = 1.0
    seed: int = 20261116


def _h(key: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha1(f"{seed}:{key}".encode()).digest()[:8], "big")


def _fp_matrix(col: pa.ChunkedArray) -> np.ndarray:
    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    buf = arr.buffers()[1]
    return np.frombuffer(buf, dtype=np.uint8, count=len(arr) * FP_BYTES, offset=arr.offset * FP_BYTES).reshape(-1, FP_BYTES)


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tanimoto of one packed fingerprint `a` (256,) against rows of `b` (n, 256)."""
    inter = _POP[np.bitwise_and(a, b)].sum(axis=1).astype(np.float64)
    na = float(_POP[a].sum())
    nb = _POP[b].sum(axis=1).astype(np.float64)
    den = na + nb - inter
    return np.where(den > 0, inter / np.maximum(den, 1), 0.0)


def _neutral(mz, adduct, mode) -> float:
    m = neutral_mass(mz, adduct)
    if math.isnan(m) and mz is not None and mode in FALLBACK_SHIFT:
        m = mz - FALLBACK_SHIFT[mode]
    return m


def score_candidates(test: pa.Table, train_path: str, assets_dir: str, cfg: Config = Config(),
                     reference_row_mask=None, log=print) -> dict:
    """Return {molecule_id: {"mass", "train": [(key, smiles, s1, ppm)], "coconut": [(fast, smiles, s2, ppm)],
    "pad": [(key, smiles)]}}. Pass the result to merge()."""
    t0 = time.time()
    say = lambda m: log(f"[{time.time()-t0:7.1f}s] {m}")

    smap = pq.read_table(f"{assets_dir}/structure_map.parquet")
    s_smiles = smap["normalized_smiles"].to_pylist()
    s_key = smap["scoring_ik14"].to_pylist()
    s_ik = smap["inchikey14"].to_pylist()
    s_mass = smap["exact_mass"].to_numpy()
    s_fp = _fp_matrix(smap["fp"])
    smiles_index = pa.array(s_smiles)
    del smap

    meta = pq.read_table(train_path, columns=["normalized_smiles", "ionization_mode", "adduct", "precursor_error_ppm"],
                         read_dictionary=["ionization_mode", "adduct"]).unify_dictionaries().combine_chunks()
    n_train = meta.num_rows
    sidx = pc.index_in(meta["normalized_smiles"], value_set=smiles_index)
    if pc.sum(pc.is_null(sidx)).as_py():
        raise ValueError("training SMILES missing from structure_map.parquet; rebuild the assets")
    sidx = sidx.to_numpy(zero_copy_only=False).astype(np.int64)
    meta = meta.drop_columns(["normalized_smiles"])
    del smiles_index

    ok = np.ones(n_train, dtype=bool)
    if reference_row_mask is not None:
        ok &= reference_row_mask(np.arange(n_train, dtype=np.int64), pa.array([s_key[i] for i in sidx]))
    err = meta["precursor_error_ppm"].to_numpy(zero_copy_only=False)
    ok_lab = ok & (np.isnan(err) | (np.abs(err) <= cfg.ref_max_abs_ppm))
    del err

    # candidate pool and representative structure per scoring key (most reference spectra, then smallest SMILES)
    cnt = np.bincount(sidx[ok], minlength=len(s_key))
    best: dict[str, int] = {}
    for si in np.flatnonzero(cnt):
        k = s_key[si]
        b = best.get(k)
        if b is None or cnt[si] > cnt[b] or (cnt[si] == cnt[b] and s_smiles[si] < s_smiles[b]):
            best[k] = si
    pool = sorted((float(s_mass[si]), k) for k, si in best.items())
    pool_mass = [m for m, _ in pool]
    pool_keys = [k for _, k in pool]
    key_mass = {k: m for m, k in pool}
    say(f"train metadata: {n_train:,} spectra; candidate pool {len(pool_keys):,} structures")

    # ---- test molecules -----------------------------------------------------------------------
    qspec: dict[str, list[tuple[int, str]]] = {}
    nm: dict[str, list[float]] = {}
    for i, (mid, mz, ad, md) in enumerate(zip(test["molecule_id"].to_pylist(), test["precursor_mz"].to_pylist(),
                                              test["adduct"].to_pylist(), test["ionization_mode"].to_pylist())):
        qspec.setdefault(mid, []).append((i, md))
        nm.setdefault(mid, []).append(_neutral(mz, ad, md))
    est = {m: (float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")) for m, v in nm.items()}

    def window(m: float) -> list[str]:
        if not math.isfinite(m):
            return []
        return pool_keys[bisect_left(pool_mass, m * (1 - cfg.ppm_window * 1e-6)):
                         bisect_right(pool_mass, m * (1 + cfg.ppm_window * 1e-6))]

    cands = {mid: window(m) for mid, m in est.items()}
    need_modes: dict[str, set[str]] = {}
    for mid, cs in cands.items():
        modes = {md for _, md in qspec[mid]}
        for c in cs:
            need_modes.setdefault(c, set()).update(modes)

    # ---- reference spectra: class-1 (per candidate) and neighbour index (per molecule) ------------
    test_adducts = set(ADDUCT_SHIFT)
    rows = np.flatnonzero(ok_lab)
    r_mode = pc.take(meta["ionization_mode"], pa.array(rows)).to_pylist()
    r_add = pc.take(meta["adduct"], pa.array(rows)).to_pylist()
    del meta
    b1: dict[tuple[str, str], list] = {}
    bn: dict[tuple[str, str], list] = {}
    for r, md, ad in zip(rows.tolist(), r_mode, r_add):
        k = s_key[sidx[r]]
        item = (ad not in test_adducts, _h(str(r), cfg.seed), r)
        bn.setdefault((k, md), []).append(item)
        if k in need_modes and md in need_modes[k]:
            b1.setdefault((k, md), []).append(item)
    del rows, r_mode, r_add
    sel1 = {kk: [r for *_, r in sorted(v)[: cfg.max_ref_per_candidate_mode]] for kk, v in b1.items()}
    seln = [(r, k, md) for (k, md), v in bn.items() for *_, r in sorted(v)[: cfg.nb_ref_per_molecule_mode]]
    del b1, bn
    gc.collect()
    rows1 = {r for v in sel1.values() for r in v}
    rowsn = {r for r, _, _ in seln}
    need = np.array(sorted(rows1 | rowsn), dtype=np.int64)
    say(f"reference spectra: {len(rows1):,} class-1, {len(rowsn):,} neighbour-index ({len(need):,} distinct)")

    def curate(mzs, its, pmz, n):
        mz, it = clean_spectrum(mzs or [], its or [], pmz, min_rel_intensity=cfg.min_rel_intensity, max_peaks=n,
                                precursor_margin=cfg.precursor_margin)
        return mz, entropy_weight(it).astype(np.float32 if n == cfg.nb_ref_peaks else np.float64)

    peaks1: dict[int, tuple] = {}
    peaksn: dict[int, tuple] = {}
    pf = pq.ParquetFile(train_path, memory_map=True, pre_buffer=False, buffer_size=8 << 20)
    start = 0
    for rg in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg).num_rows
        lo, hi = np.searchsorted(need, [start, start + n_rg])
        pos = start
        start += n_rg
        if hi == lo:
            continue
        for batch in pf.iter_batches(batch_size=4096, row_groups=[rg],
                                     columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]):
            a, b = np.searchsorted(need, [pos, pos + batch.num_rows])
            if b > a:
                sub = batch.take(pa.array(need[a:b] - pos))
                for r, mzs, its, pmz in zip(need[a:b].tolist(), sub.column(0).to_pylist(), sub.column(1).to_pylist(),
                                            sub.column(2).to_pylist()):
                    if r in rows1:
                        peaks1[r] = curate(mzs, its, pmz, cfg.max_peaks)
                    if r in rowsn:
                        peaksn[r] = curate(mzs, its, pmz, cfg.nb_ref_peaks)
            pos += batch.num_rows
    say(f"loaded peaks ({len(peaks1):,} class-1, {len(peaksn):,} index)")

    qp = [curate(m, i, p, cfg.max_peaks) for m, i, p in zip(test["ms2_mzs"].to_pylist(),
                                                            test["ms2_normalized_intensities"].to_pylist(),
                                                            test["precursor_mz"].to_pylist())]

    # ---- neighbour index ------------------------------------------------------------------------
    nb_keys = sorted({k for _, k, _ in seln})
    nb_idx = {k: i for i, k in enumerate(nb_keys)}
    index = {}
    for md in ("positive", "negative"):
        rr = [(r, k) for r, k, m in seln if m == md]
        index[md] = FragmentIndex([peaksn[r] for r, _ in rr], np.array([nb_idx[k] for _, k in rr], np.int64))
    del peaksn, seln
    gc.collect()
    nb_fp = s_fp[[best[k] if k in best else 0 for k in nb_keys]]
    say(f"neighbour index: {index['positive'].n:,} positive / {index['negative'].n:,} negative spectra")

    # ---- COCONUT --------------------------------------------------------------------------------
    co = pq.read_table(f"{assets_dir}/coconut.parquet", columns=["smiles", "fast_ik14", "exact_mass", "fp"])
    c_mass = co["exact_mass"].to_numpy().tolist()
    c_smiles = co["smiles"].to_pylist()
    c_fast = co["fast_ik14"].to_pylist()
    c_fp = _fp_matrix(co["fp"])
    del co

    # ---- score ----------------------------------------------------------------------------------
    out = {}
    for mid in qspec:
        m = est[mid]
        train_list = []
        for c in cands[mid]:
            per_q = []
            for qi, md in qspec[mid]:
                qmz, qw = qp[qi]
                bst = 0.0
                for r in sel1.get((c, md), ()):
                    rmz, rw = peaks1[r]
                    s = entropy_similarity(qmz, qw, rmz, rw, cfg.fragment_tol)
                    if s > bst:
                        bst = s
                per_q.append(bst)
            train_list.append((c, s_smiles[best[c]], float(np.mean(per_q)), abs(m - key_mass[c]) / m * 1e6))

        coco_list = []
        nb = (np.zeros((0, FP_BYTES), np.uint8), np.zeros(0))
        nb_struct = []
        train_ik = {s_ik[best[c]] for c in cands[mid]}
        if math.isfinite(m):
            total = np.zeros(len(nb_keys), dtype=np.float64)
            for qi, md in qspec[mid]:
                s = index[md].search(qp[qi][0], qp[qi][1].astype(np.float32), tol=cfg.fragment_tol)
                bm = np.zeros(len(nb_keys), dtype=np.float32)
                nz = np.flatnonzero(s)
                np.maximum.at(bm, index[md].owner[nz], s[nz])
                total += bm
            total /= len(qspec[mid])
            k = min(cfg.k_neighbours, len(nb_keys))
            top = np.argpartition(-total, k - 1)[:k] if k else np.array([], int)
            top = top[np.argsort(-total[top])]
            w = total[top]
            nb = (nb_fp[top].copy(), w.copy())
            nb_struct = [(nb_keys[i], s_smiles[best[nb_keys[i]]]) for i in top]  # diagnostics only (exp11)
            a, b = bisect_left(c_mass, m * (1 - cfg.ppm_window * 1e-6)), bisect_right(c_mass, m * (1 + cfg.ppm_window * 1e-6))
            for i in range(a, b):
                if c_fast[i] in train_ik:
                    continue
                sims = tanimoto(c_fp[i], nb_fp[top]) if len(top) else np.zeros(0)
                s2 = float(np.dot(w, sims) / w.sum()) if w.sum() > 0 else 0.0
                coco_list.append((c_fast[i], c_smiles[i], s2, abs(m - c_mass[i]) / m * 1e6))

        pad = []
        if pool_keys:
            ref_m = m if math.isfinite(m) else pool_mass[len(pool_mass) // 2]
            j = bisect_left(pool_mass, ref_m)
            lo, hi = j - 1, j
            while len(pad) < MAX_GUESSES * 2 and (lo >= 0 or hi < len(pool_keys)):
                take_hi = lo < 0 or (hi < len(pool_keys) and abs(pool_mass[hi] - ref_m) <= abs(pool_mass[lo] - ref_m))
                kk = pool_keys[hi] if take_hi else pool_keys[lo]
                hi, lo = (hi + 1, lo) if take_hi else (hi, lo - 1)
                pad.append((kk, s_smiles[best[kk]]))
        out[mid] = {"mass": m, "train": train_list, "coconut": coco_list, "pad": pad,
                    "nb": nb, "nb_struct": nb_struct, "exclude_fast": train_ik | {f for f, *_ in coco_list}}
    say(f"scored {len(out)} molecules")
    return out


def load_external(path: str) -> dict:
    """Load an external candidate table (e.g. pubchem.parquet from scripts/build_pubchem_asset.py) for score_external.
    SMILES and keys stay as pyarrow arrays and are only converted per mass window, so 10M+ rows fit in a few GB."""
    t = pq.read_table(path, columns=["fast_ik14", "smiles", "mass", "np_score", "fp"])
    for c in t.column_names:  # fail visibly rather than rank on incomplete records
        if t[c].null_count:
            raise ValueError(f"{path}: {t[c].null_count} null values in column {c!r}")
    mass = t["mass"].to_numpy()
    if not np.all(np.isfinite(mass)) or not np.all(np.isfinite(t["np_score"].to_numpy())):
        raise ValueError(f"{path}: non-finite mass or np_score")
    if len(mass) > 1 and not np.all(np.diff(mass) >= 0):
        raise ValueError(f"{path}: rows must be sorted by mass")
    return {"ext_mass": mass, "ext_fast": t["fast_ik14"].combine_chunks(), "ext_smiles": t["smiles"].combine_chunks(),
            "ext_fp": _fp_matrix(t["fp"]), "ext_np": t["np_score"].to_numpy()}


def score_external(scored: dict, ext_mass: np.ndarray, ext_fast: list, ext_smiles: list, ext_fp: np.ndarray,
                   ext_np: np.ndarray, ppm_window: float = 10.0) -> dict:
    """Analog-transfer score (same s2 as COCONUT) for an external structure source, e.g. PubChem (exp10).
    ext_* are parallel arrays sorted by mass; ext_fp is (n, 256) uint8. Candidates whose fast key is already a training or
    COCONUT candidate for that molecule are skipped. Returns {mid: [(fast, smiles, s2, ppm, np_score), ...]}."""
    out = {}
    for mid, d in scored.items():
        m = d["mass"]
        lst = []
        top_fp, w = d["nb"]
        if math.isfinite(m) and len(w) and w.sum() > 0:
            a, b = np.searchsorted(ext_mass, [m * (1 - ppm_window * 1e-6), m * (1 + ppm_window * 1e-6)])
            a, b = int(a), int(b)
            if b > a:
                fp = ext_fp[a:b]
                inter = _POP[np.bitwise_and(fp[:, None, :], top_fp[None, :, :])].sum(axis=2).astype(np.float64)
                na = _POP[fp].sum(axis=1).astype(np.float64)[:, None]
                nb = _POP[top_fp].sum(axis=1).astype(np.float64)[None, :]
                den = na + nb - inter
                sims = np.where(den > 0, inter / np.maximum(den, 1), 0.0)
                s2 = sims @ w / w.sum()
                ex = d["exclude_fast"]
                win_fast, win_smi = ext_fast[a:b], ext_smiles[a:b]  # lists, or pyarrow arrays (sliced zero-copy)
                if hasattr(win_fast, "to_pylist"):
                    win_fast, win_smi = win_fast.to_pylist(), win_smi.to_pylist()
                for j in range(b - a):
                    f = win_fast[j]
                    if f in ex:
                        continue
                    lst.append((f, win_smi[j], float(s2[j]), abs(m - ext_mass[a + j]) / m * 1e6, float(ext_np[a + j])))
        out[mid] = lst
    return out


def merge(scored: dict, lam: float, seed: int = 20261116, n: int = MAX_GUESSES, external: dict | None = None,
          ext_mu: float = 1.0, ext_tau: float = math.inf) -> dict[str, list[tuple[str, str, str]]]:
    """Rank per molecule. Returns {mid: [(kind, id, smiles), ...]}, where kind is 'train' (id = scoring key),
    'coconut' or 'external' (id = fast key). External candidates (from score_external) with np_score >= ext_tau are
    scored lam * ext_mu * s2; with external=None (default) the result is exactly the sub002 ranking."""
    res = {}
    for mid, d in scored.items():
        items = [(-s1, ppm, _h(k, seed), "train", k, smi) for k, smi, s1, ppm in d["train"]]
        items += [(-lam * s2, ppm, _h(f, seed), "coconut", f, smi) for f, smi, s2, ppm in d["coconut"]]
        if external is not None:
            items += [(-lam * ext_mu * s2, ppm, _h(f, seed), "external", f, smi)
                      for f, smi, s2, ppm, nps in external.get(mid, ()) if nps >= ext_tau]
        items.sort()
        ranked = [(kind, i, smi) for *_, kind, i, smi in items[:n]]
        have = {i for _, i, _ in ranked}
        for k, smi in d["pad"]:
            if len(ranked) >= n:
                break
            if k not in have:
                have.add(k)
                ranked.append(("train", k, smi))
        res[mid] = ranked
    return res


def write_submission(ranked: dict, molecule_ids, path: str) -> None:
    import csv

    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        for mid in molecule_ids:
            guesses = [smi for _, _, smi in ranked.get(mid, [])][:MAX_GUESSES] or ["C"]
            for g in guesses:
                if "," in g or ";" in g:
                    raise ValueError(f"bad SMILES for {mid}: {g!r}")
            w.writerow([mid, ";".join(guesses)])
