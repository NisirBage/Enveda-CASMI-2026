"""In-silico fragmentation (MetFrag-style bond disconnection) and spectrum explanation score (exp16).

fragment_masses (RDKit; offline): neutral masses of the connected fragments obtained by cutting up to two bonds of the heavy-atom graph.
  - one cut: every acyclic bond (a bridge) -> two fragments;
  - two cuts: every pair of acyclic bonds, and every pair of bonds in the same smallest ring (ring opening with a cleavage);
  - each atom carries its monoisotopic mass plus its implicit/explicit hydrogens; fragments keep their own hydrogens
    (hydrogen rearrangements are handled at matching time by +/- k H shifts);
  - the whole molecule is not a fragment; masses rounded to 1e-5 Da and deduplicated; at most `max_pairs` two-cut pairs, taken
    in a fixed bond-index order (deterministic).
explanation_score (numpy only): intensity-weighted share of a query spectrum's peaks that some fragment explains as
  m/z = M_frag + k * m_H +/- m_proton (positive / negative mode), k in {-2..+2}, within `tol` Da. Weights are sqrt(intensity).
"""

from __future__ import annotations

import numpy as np

M_H = 1.00782503207
M_PROTON = 1.00727646688
H_SHIFTS = np.arange(-2, 3) * M_H


def fragment_masses(smiles: str, max_pairs: int = 3000) -> np.ndarray:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return np.zeros(0)
    pt = Chem.GetPeriodicTable()
    n = mol.GetNumAtoms()
    am = np.array([pt.GetMostCommonIsotopeMass(a.GetSymbol()) + a.GetTotalNumHs() * M_H for a in mol.GetAtoms()])
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    adj = [[] for _ in range(n)]
    for bi, (u, v) in enumerate(bonds):
        adj[u].append((v, bi))
        adj[v].append((u, bi))
    ri = mol.GetRingInfo()
    acyclic = [bi for bi, b in enumerate(mol.GetBonds()) if not b.IsInRing()]
    ring_pairs = []
    for ring in ri.BondRings():
        rb = sorted(ring)
        ring_pairs += [(rb[i], rb[j]) for i in range(len(rb)) for j in range(i + 1, len(rb))]
    pairs = [(acyclic[i], acyclic[j]) for i in range(len(acyclic)) for j in range(i + 1, len(acyclic))] + ring_pairs
    pairs = pairs[:max_pairs]

    def components(cut):
        seen = [-1] * n
        comps = []
        for s in range(n):
            if seen[s] >= 0:
                continue
            stack, members = [s], []
            seen[s] = len(comps)
            while stack:
                x = stack.pop()
                members.append(x)
                for y, bi in adj[x]:
                    if bi not in cut and seen[y] < 0:
                        seen[y] = len(comps)
                        stack.append(y)
            comps.append(members)
        return comps

    frags = set()
    for bi in acyclic:
        for c in components({bi}):
            if len(c) < n:
                frags.add(round(float(am[c].sum()), 5))
    for p in pairs:
        cs = components(set(p))
        if len(cs) > 1:
            for c in cs:
                frags.add(round(float(am[c].sum()), 5))
    return np.array(sorted(frags), dtype=np.float64)


def explanation_score(mz: np.ndarray, intensity: np.ndarray, frag: np.ndarray, mode: str, tol: float = 0.01) -> float:
    """Share (sqrt-intensity weighted) of query peaks explained by any fragment ion. 0 if no peaks or no fragments."""
    mz = np.asarray(mz, float)
    w = np.sqrt(np.clip(np.asarray(intensity, float), 0, None))
    if mz.size == 0 or w.sum() <= 0 or frag.size == 0:
        return 0.0
    charge = M_PROTON if mode == "positive" else -M_PROTON
    ions = np.sort((frag[:, None] + H_SHIFTS[None, :]).ravel() + charge)
    j = np.searchsorted(ions, mz)
    lo = np.abs(mz - ions[np.clip(j - 1, 0, len(ions) - 1)])
    hi = np.abs(ions[np.clip(j, 0, len(ions) - 1)] - mz)
    hit = np.minimum(lo, hi) <= tol
    return float(w[hit].sum() / w.sum())
