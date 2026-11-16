"""Evaluation helpers shared by all experiments.

Two paths, which must agree:
  - key_ranks(): fast rank of the answer key inside a ranked candidate-key list (any depth, so recall@K beyond 25 is possible).
  - official_mrr(): builds the actual submission rows (top-25 SMILES) and runs the ported official scorer.
"""

from __future__ import annotations

import ctypes
import math
import os
from collections.abc import Mapping, Sequence

from casmi.metric import MAX_RANK, reciprocal_ranks


def key_ranks(ranked_keys: Mapping[str, Sequence[str]], answers: Mapping[str, str]) -> dict[str, int | None]:
    """1-based rank of the answer key in each molecule's ranked candidate keys, or None if absent."""
    out = {}
    for mol, ans in answers.items():
        lst = ranked_keys.get(mol, ())
        try:
            out[mol] = list(lst).index(ans) + 1
        except ValueError:
            out[mol] = None
    return out


def summarize(ranks: Mapping[str, int | None], ks: Sequence[int] = (1, 5, 10, 25, 100)) -> dict:
    n = len(ranks)
    vals = list(ranks.values())
    res = {"n": n, "mrr@25": sum(1.0 / r for r in vals if r and r <= MAX_RANK) / n if n else math.nan}
    for k in ks:
        res[f"recall@{k}"] = sum(1 for r in vals if r and r <= k) / n if n else math.nan
    res["recall@pool"] = sum(1 for r in vals if r) / n if n else math.nan
    return res


def official_mrr(
    ranked_smiles: Mapping[str, Sequence[str]], answer_smiles: Mapping[str, str]
) -> tuple[float, dict[str, int | None]]:
    """Score through the ported official metric. Molecules with no candidates get a dummy guess, as a real submission must."""
    rows = []
    for mol in answer_smiles:
        guesses = list(ranked_smiles.get(mol, ()))[:MAX_RANK] or ["C"]
        rows.append((mol, ";".join(guesses)))
    ranks = reciprocal_ranks(answer_smiles, rows)
    mrr = sum(1.0 / r for r in ranks.values() if r) / len(ranks)
    return mrr, ranks


def peak_memory_mb() -> float:
    """Peak working set of this process in MB (Windows), or NaN elsewhere."""
    if os.name != "nt":
        try:
            import resource

            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        except Exception:
            return math.nan

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return math.nan
    return pmc.PeakWorkingSetSize / 2**20
