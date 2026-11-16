"""MS/MS peak curation and spectral similarity (cosine and spectral entropy).

Similarities:
- cosine: greedy one-to-one peak matching within an absolute m/z tolerance, square-root intensities.
- entropy: weighted spectral entropy similarity (Li et al., Nature Methods 2021). With p and q each normalised
  to sum 1, the similarity reduces to a sum over matched peak pairs (a, b):
      sim = sum[(a+b) ln(a+b) - a ln a - b ln b] / ln 4
  Unmatched peaks contribute nothing. Peaks are matched greedily one-to-one by intensity product.
  The "weighted" variant raises intensities to the power (0.25 + 0.25*S) when the spectrum's entropy S < 3,
  as in the original paper.
"""

from __future__ import annotations

import math

import numpy as np

LN4 = math.log(4.0)


def clean_spectrum(
    mzs, intensities, precursor_mz: float, *, min_rel_intensity: float = 0.01, max_peaks: int = 50,
    precursor_margin: float = 1.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop the precursor region and anything above it, apply a relative-intensity floor, keep the top-N peaks.

    Returns (mz, intensity) as float32, sorted by m/z, with intensity scaled so the max is 1. Arrays may be empty.
    """
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(intensities, dtype=np.float64)
    keep = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    if precursor_mz is not None and np.isfinite(precursor_mz):
        keep &= mz < precursor_mz - precursor_margin
    mz, it = mz[keep], it[keep]
    if it.size == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    it = it / it.max()
    keep = it >= min_rel_intensity
    mz, it = mz[keep], it[keep]
    if it.size > max_peaks:
        top = np.argpartition(-it, max_peaks - 1)[:max_peaks]
        mz, it = mz[top], it[top]
    order = np.argsort(mz)
    return mz[order].astype(np.float32), it[order].astype(np.float32)


def _greedy_match(amz, aint, bmz, bint, tol):
    """One-to-one matching of peaks within tol, greedily by descending intensity product. Returns index arrays."""
    if amz.size == 0 or bmz.size == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    # both sorted by m/z: restrict to candidate pairs within tolerance
    lo = np.searchsorted(bmz, amz - tol, side="left")
    hi = np.searchsorted(bmz, amz + tol, side="right")
    counts = hi - lo
    if counts.sum() == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    ai = np.repeat(np.arange(amz.size), counts)
    bj = np.concatenate([np.arange(l, h) for l, h in zip(lo, hi) if h > l])
    if np.all(counts <= 1) and np.unique(bj).size == bj.size:
        return ai, bj  # already one-to-one
    order = np.argsort(-(aint[ai] * bint[bj]), kind="stable")
    used_a, used_b, ra, rb = set(), set(), [], []
    for k in order:
        x, y = int(ai[k]), int(bj[k])
        if x not in used_a and y not in used_b:
            used_a.add(x)
            used_b.add(y)
            ra.append(x)
            rb.append(y)
    return np.asarray(ra, np.int64), np.asarray(rb, np.int64)


def cosine(amz, aint, bmz, bint, tol: float = 0.01) -> float:
    if amz.size == 0 or bmz.size == 0:
        return 0.0
    a = np.sqrt(aint.astype(np.float64))
    b = np.sqrt(bint.astype(np.float64))
    i, j = _greedy_match(amz, a, bmz, b, tol)
    if i.size == 0:
        return 0.0
    return float(np.dot(a[i], b[j]) / (np.linalg.norm(a) * np.linalg.norm(b)))


def entropy_weight(intensities: np.ndarray) -> np.ndarray:
    """Normalise to sum 1 and apply the entropy-dependent intensity weighting from Li et al. 2021."""
    p = intensities.astype(np.float64)
    s = p.sum()
    if s <= 0:
        return p
    p = p / s
    ent = float(-(p * np.log(p)).sum())
    if ent < 3.0:
        p = np.power(p, 0.25 + 0.25 * ent)
        p = p / p.sum()
    return p


def entropy_similarity(amz, aw, bmz, bw, tol: float = 0.01) -> float:
    """Entropy similarity for spectra whose intensities are already entropy-weighted (see entropy_weight)."""
    if amz.size == 0 or bmz.size == 0:
        return 0.0
    i, j = _greedy_match(amz, aw, bmz, bw, tol)
    if i.size == 0:
        return 0.0
    a, b = aw[i], bw[j]
    ab = a + b
    val = (ab * np.log(ab) - a * np.log(a) - b * np.log(b)).sum() / LN4
    return float(min(1.0, max(0.0, val)))
