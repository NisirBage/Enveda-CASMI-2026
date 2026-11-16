"""Fragment-peak index for fast whole-library entropy-similarity search (flash-entropy style).

All reference peaks are stored in one array sorted by m/z. A query is scored against every reference spectrum at
once: each query peak looks up the reference peaks within tolerance, and the per-pair entropy terms
    (a+b) ln(a+b) - a ln a - b ln b        (a, b = entropy-weighted intensities)
are summed per reference spectrum and divided by ln 4. Unlike casmi.spectra.entropy_similarity, matches aren't forced
one-to-one, so two close query peaks can both match one reference peak. This is the usual flash-search approximation.
Scores are clipped to [0, 1].
"""

from __future__ import annotations

import math

import numpy as np

LN4 = math.log(4.0)


class FragmentIndex:
    def __init__(self, peaks: list[tuple[np.ndarray, np.ndarray]], owner: np.ndarray):
        """peaks[i] = (mz, entropy-weighted intensity) of reference spectrum i; owner[i] = an id for spectrum i."""
        lens = np.fromiter((len(m) for m, _ in peaks), dtype=np.int64, count=len(peaks))
        mz = np.concatenate([m for m, _ in peaks]).astype(np.float32) if peaks else np.empty(0, np.float32)
        w = np.concatenate([x for _, x in peaks]).astype(np.float32) if peaks else np.empty(0, np.float32)
        spec = np.repeat(np.arange(len(peaks), dtype=np.int32), lens)
        order = np.argsort(mz, kind="stable")
        self.mz, self.w, self.spec = mz[order], w[order], spec[order]
        self.wlogw = (self.w * np.log(np.maximum(self.w, 1e-30))).astype(np.float32)
        self.owner = np.asarray(owner)
        self.n = len(peaks)

    def search(self, qmz: np.ndarray, qw: np.ndarray, tol: float = 0.01) -> np.ndarray:
        """Entropy similarity of the query against every reference spectrum (dense float32 array of length n)."""
        out = np.zeros(self.n, dtype=np.float64)
        if qmz.size == 0 or self.n == 0:
            return out.astype(np.float32)
        lo = np.searchsorted(self.mz, qmz - tol, side="left")
        hi = np.searchsorted(self.mz, qmz + tol, side="right")
        lens = hi - lo
        tot = int(lens.sum())
        if tot == 0:
            return out.astype(np.float32)
        starts = np.repeat(lo - np.concatenate(([0], np.cumsum(lens)[:-1])), lens)
        idx = starts + np.arange(tot)
        a = np.repeat(qw.astype(np.float64), lens)
        b = self.w[idx].astype(np.float64)
        ab = a + b
        contrib = ab * np.log(ab) - a * np.log(np.maximum(a, 1e-30)) - self.wlogw[idx]
        np.add.at(out, self.spec[idx], contrib)
        return np.clip(out / LN4, 0.0, 1.0).astype(np.float32)

    def nbytes(self) -> int:
        return self.mz.nbytes + self.w.nbytes + self.spec.nbytes + self.wlogw.nbytes
