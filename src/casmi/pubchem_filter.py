"""Record-level rules for filtering PubChem CID-Mass / CID-SMILES (stages 1-2, no RDKit). Used by scripts/filter_pubchem.py.

Stage 1 (CID-Mass line "CID\\tformula\\tmonoisotopic\\texact"):
    keep if the monoisotopic mass is in [MASS_LO, MASS_HI], the formula is uncharged, contains carbon, and only uses
    C, H, N, O, P, S, F, Cl, Br, I.
Stage 2 (CID-SMILES line "CID\\tSMILES"), joined to stage 1 on CID:
    keep if the SMILES is non-empty, single-component (no '.'), and has no isotope labels such as [2H] or [13C].

Mass bounds: the host states test monoisotopic masses range "from 157 to 1,159 Da" (rounded), so the exact bounds are
taken as 156.5-1159.5 Da. A 20 ppm margin is added so a candidate at the edge of a 20 ppm window around the extreme masses is kept.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

PPM_MARGIN = 20e-6
MASS_LO = 156.5 * (1 - PPM_MARGIN)
MASS_HI = 1159.5 * (1 + PPM_MARGIN)
ALLOWED = frozenset({"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"})
_ELEM = re.compile(r"([A-Z][a-z]?)(\d*)")
_FORMULA_OK = re.compile(r"^(?:[A-Z][a-z]?\d*)+$")
_ISOTOPE = re.compile(r"\[\d+[A-Z]")


def parse_mass_line(line: str):
    """Return (cid, formula, monoisotopic_mass), or (None, reason) for a malformed line."""
    p = line.rstrip("\r\n").split("\t")
    if len(p) < 3:
        return None, "too_few_fields"
    try:
        cid = int(p[0])
    except ValueError:
        return None, "bad_cid"
    if cid <= 0:
        return None, "bad_cid"
    try:
        mass = float(p[2])
    except ValueError:
        return None, "bad_mass"
    if mass != mass or mass <= 0:
        return None, "bad_mass"
    if not p[1]:
        return None, "empty_formula"
    return (cid, p[1], mass), None


def stage1_reason(formula: str, mass: float) -> str | None:
    """None if kept, otherwise the rejection reason."""
    if not (MASS_LO <= mass <= MASS_HI):
        return "mass_out_of_range"
    if "+" in formula or "-" in formula:
        return "charged"
    if not _FORMULA_OK.match(formula):
        return "unparseable_formula"
    els = {e for e, _ in _ELEM.findall(formula)}
    if "C" not in els:
        return "no_carbon"
    if not els <= ALLOWED:
        return "disallowed_element"
    return None


def parse_smiles_line(line: str):
    """Return (cid, smiles), or (None, reason) for a malformed line."""
    s = line.rstrip("\r\n")
    tab = s.find("\t")
    if tab < 0:
        return None, "no_tab"
    try:
        cid = int(s[:tab])
    except ValueError:
        return None, "bad_cid"
    smi = s[tab + 1:].strip()
    if not smi:
        return None, "empty_smiles"
    return (cid, smi), None


def stage2_reason(smiles: str) -> str | None:
    if "." in smiles:
        return "multi_component"
    if _ISOTOPE.search(smiles):
        return "isotope_labelled"
    if any(c.isspace() for c in smiles):
        return "whitespace_in_smiles"
    return None


def merge_join(left: Iterator[tuple], right: Iterator[tuple], on_left_only=None, on_right_only=None) -> Iterator[tuple]:
    """Inner-join two iterators of tuples, each strictly ascending in element 0 (the CID). Yields (left, right) pairs.

    Raises ValueError if either side isn't strictly ascending (duplicate or out-of-order CIDs make the join unreliable).
    on_left_only / on_right_only are called with unmatched rows (for counting).
    """
    left, right = _ascending(left, "left"), _ascending(right, "right")
    lnext = next(left, None)
    rnext = next(right, None)
    while lnext is not None and rnext is not None:
        if lnext[0] == rnext[0]:
            yield lnext, rnext
            lnext, rnext = next(left, None), next(right, None)
        elif lnext[0] < rnext[0]:
            if on_left_only:
                on_left_only(lnext)
            lnext = next(left, None)
        else:
            if on_right_only:
                on_right_only(rnext)
            rnext = next(right, None)
    while lnext is not None:  # drain both sides so ordering is validated to the end
        if on_left_only:
            on_left_only(lnext)
        lnext = next(left, None)
    while rnext is not None:
        if on_right_only:
            on_right_only(rnext)
        rnext = next(right, None)


def _ascending(it: Iterator[tuple], side: str) -> Iterator[tuple]:
    last = None
    for row in it:
        if last is not None and row[0] <= last:
            raise ValueError(f"{side} side not strictly ascending at CID {row[0]} (previous {last})")
        last = row[0]
        yield row


# ---- formula-only prefilter (exp08) ---------------------------------------------------------------
FEATURES = ["F", "Cl", "Br", "I", "halogens", "P", "S", "N_per_C", "O_per_C", "P_per_C", "S_per_C", "hetero_per_C",
            "H_per_C", "DBE_per_C"]
TWO_SIDED = ("H_per_C", "DBE_per_C")


def formula_counts(formula: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for el, n in _ELEM.findall(formula):
        counts[el] = counts.get(el, 0) + (int(n) if n else 1)
    return counts


def formula_features(formula: str) -> dict[str, float] | None:
    """Features of an uncharged formula, or None if it has no carbon."""
    c = formula_counts(formula)
    C = c.get("C", 0)
    if C == 0:
        return None
    g = lambda e: c.get(e, 0)
    hal = g("F") + g("Cl") + g("Br") + g("I")
    dbe = C - (g("H") + hal) / 2 + (g("N") + g("P")) / 2 + 1
    return {"F": g("F"), "Cl": g("Cl"), "Br": g("Br"), "I": g("I"), "halogens": hal, "P": g("P"), "S": g("S"),
            "N_per_C": g("N") / C, "O_per_C": g("O") / C, "P_per_C": g("P") / C, "S_per_C": g("S") / C,
            "hetero_per_C": (g("N") + g("O") + g("P") + g("S") + hal) / C, "H_per_C": g("H") / C, "DBE_per_C": dbe / C}


def passes_prefilter(feat: dict[str, float] | None, bounds: dict[str, list]) -> bool:
    """bounds: feature -> [lower or None, upper]. Features outside any bound fail."""
    if feat is None:
        return False
    for k, (lo, hi) in bounds.items():
        v = feat[k]
        if v > hi or (lo is not None and v < lo):
            return False
    return True
